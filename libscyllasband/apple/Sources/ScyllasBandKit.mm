#import "include/ScyllasBandKit.h"

#include "scyllasband.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

NSErrorDomain const ScyllasBandErrorDomain = @"org.scyllasband.ScyllasBandKit";
NSErrorUserInfoKey const SBScyllasBandScoreNoteIndexKey = @"SBScyllasBandScoreNoteIndex";
SBScyllasBandDeliveryControl const SBScyllasBandDeliveryControlIntensity = @"intensity";
SBScyllasBandDeliveryControl const SBScyllasBandDeliveryControlPace = @"pace";
SBScyllasBandDeliveryControl const SBScyllasBandDeliveryControlPitch = @"pitch";

namespace {

BOOL fail(NSError **error, SBScyllasBandErrorCode code, NSString *message) {
    if (error != nullptr) {
        *error = [NSError errorWithDomain:ScyllasBandErrorDomain code:code userInfo:@{NSLocalizedDescriptionKey: message}];
    }
    return NO;
}

NSString *last_error_or(NSString *fallback) {
    const char *detail = scyllasband_last_error();
    NSString *message = detail && detail[0] ? [NSString stringWithUTF8String:detail] : nil;
    return message.length ? message : fallback;
}

SBScyllasBandErrorCode error_code(ScyllasBandStatus status) {
    switch (status) {
        case SCYLLASBAND_ERROR_INVALID_ARGUMENT: return SBScyllasBandErrorInvalidArgument;
        case SCYLLASBAND_ERROR_CANCELLED: return SBScyllasBandErrorCancelled;
        default: return SBScyllasBandErrorRuntime;
    }
}

NSArray<NSString *> *string_array(id value) {
    NSMutableArray<NSString *> *out = [NSMutableArray array];
    for (id item in [value isKindOfClass:NSArray.class] ? value : @[]) {
        if ([item isKindOfClass:NSString.class]) [out addObject:item];
    }
    return out.copy;
}

id json_object(const char *text) {
    if (text == nullptr || text[0] == '\0') return nil;
    NSData *data = [NSData dataWithBytes:text length:std::strlen(text)];
    return [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
}

NSString *format_value(float value) {
    // Shortest form: 1 -> "1", -0.5 -> "-0.5"; -0.0001 -> "0", not "-0".
    return [NSString stringWithFormat:@"%g", std::round(value * 1000.0f) / 1000.0f + 0.0f];
}

// The released model's range for every control; the C runtime clamps into it, then into the bundle's ranges.
constexpr float kDeliveryMinimum = -2.0f;
constexpr float kDeliveryMaximum = 2.0f;

NSArray<SBScyllasBandDeliveryControl> *delivery_controls() {
    return @[SBScyllasBandDeliveryControlIntensity, SBScyllasBandDeliveryControlPace, SBScyllasBandDeliveryControlPitch];
}

// nil for nil, NaN and infinities (the voice's default); finite values clamped into -2 to 2.
NSNumber *_Nullable delivery_value(NSNumber *_Nullable value) {
    if (![value isKindOfClass:NSNumber.class]) return nil;
    const float number = value.floatValue;
    if (!std::isfinite(number)) return nil;
    return @(std::clamp(number, kDeliveryMinimum, kDeliveryMaximum));
}

NSNumber *_Nullable json_number(id value) {
    return [value isKindOfClass:NSNumber.class] && std::isfinite([value doubleValue]) ? value : nil;
}

}  // namespace

@implementation SBScyllasBandDelivery

+ (SBScyllasBandDelivery *)voiceDefault {
    return [[SBScyllasBandDelivery alloc] initWithIntensity:nil pace:nil pitch:nil];
}

+ (SBScyllasBandDelivery *)neutral {
    return [[SBScyllasBandDelivery alloc] initWithIntensity:@0 pace:@0 pitch:@0];
}

- (instancetype)initWithIntensity:(nullable NSNumber *)intensity pace:(nullable NSNumber *)pace pitch:(nullable NSNumber *)pitch {
    if ((self = [super init])) {
        _intensity = delivery_value(intensity);
        _pace = delivery_value(pace);
        _pitch = delivery_value(pitch);
    }
    return self;
}

- (NSString *)specification {
    NSMutableArray<NSString *> *terms = [NSMutableArray arrayWithCapacity:3];
    auto append = [terms](SBScyllasBandDeliveryControl control, NSNumber *value) {
        if (value != nil) [terms addObject:[NSString stringWithFormat:@"%@=%@", control, format_value(value.floatValue)]];
    };
    append(SBScyllasBandDeliveryControlIntensity, self.intensity);
    append(SBScyllasBandDeliveryControlPace, self.pace);
    append(SBScyllasBandDeliveryControlPitch, self.pitch);
    return [terms componentsJoinedByString:@","];
}

- (id)copyWithZone:(NSZone *)zone {
    return self;   // immutable
}

- (BOOL)isEqual:(id)other {
    if (![other isKindOfClass:SBScyllasBandDelivery.class]) return NO;
    return [self.specification isEqualToString:[other specification]];
}

- (NSUInteger)hash {
    return self.specification.hash;
}

- (NSString *)description {
    NSString *specification = self.specification;
    return [NSString stringWithFormat:@"<SBScyllasBandDelivery %@>", specification.length ? specification : @"voice default"];
}

@end

@interface SBScyllasBandDeliveryRange ()
- (instancetype)initWithMinimum:(float)minimum maximum:(float)maximum unit:(NSString *)unit;
@end

@implementation SBScyllasBandDeliveryRange
- (instancetype)initWithMinimum:(float)minimum maximum:(float)maximum unit:(NSString *)unit {
    if ((self = [super init])) {
        _minimum = minimum;
        _maximum = maximum;
        _unit = unit.copy;
    }
    return self;
}

- (NSString *)description {
    return [NSString stringWithFormat:@"<SBScyllasBandDeliveryRange %@ to %@ %@>", format_value(self.minimum), format_value(self.maximum), self.unit];
}
@end

@interface SBScyllasBandVoice ()
- (instancetype)initWithIdentifier:(NSString *)identifier
                         languages:(NSArray<NSString *> *)languages
                   defaultLanguage:(NSString *)defaultLanguage
                  deliveryDefaults:(SBScyllasBandDelivery *)deliveryDefaults;
@end

@implementation SBScyllasBandVoice
- (instancetype)initWithIdentifier:(NSString *)identifier
                         languages:(NSArray<NSString *> *)languages
                   defaultLanguage:(NSString *)defaultLanguage
                  deliveryDefaults:(SBScyllasBandDelivery *)deliveryDefaults {
    if ((self = [super init])) {
        _identifier = identifier.copy;
        _languages = languages.copy;
        _defaultLanguage = defaultLanguage.copy;
        _deliveryDefaults = deliveryDefaults;
    }
    return self;
}
@end

@interface SBScyllasBandSingingInfo ()
- (instancetype)initWithJSON:(nullable NSDictionary *)json;
@end

@implementation SBScyllasBandSingingInfo
- (instancetype)initWithJSON:(nullable NSDictionary *)json {
    if ((self = [super init])) {
        NSDictionary *info = [json isKindOfClass:NSDictionary.class] ? json : @{};
        auto strings = [](id value) {
            NSMutableArray<NSString *> *out = [NSMutableArray array];
            for (id item in [value isKindOfClass:NSArray.class] ? value : @[]) {
                if ([item isKindOfClass:NSString.class]) [out addObject:item];
            }
            return out.copy;
        };
        _supported = [info[@"supported"] isKindOfClass:NSNumber.class] && [info[@"supported"] boolValue];
        _styles = strings(info[@"styles"]);
        NSMutableDictionary<NSString *, NSString *> *modes = [NSMutableDictionary dictionary];
        NSDictionary *givenModes = [info[@"style_modes"] isKindOfClass:NSDictionary.class] ? info[@"style_modes"] : @{};
        for (NSString *style in givenModes) {
            if ([style isKindOfClass:NSString.class] && [givenModes[style] isKindOfClass:NSString.class]) modes[style] = givenModes[style];
        }
        _styleModes = modes.copy;
        _decoders = strings(info[@"decoders"]);
        _defaultDecoder = [info[@"default_decoder"] isKindOfClass:NSString.class] ? info[@"default_decoder"] : @"vocos";
        _hasBigVGAN = [_decoders containsObject:@"bigvgan"];
        _steps = json_number(info[@"steps"]).integerValue;
        _sampler = [info[@"sampler"] isKindOfClass:NSString.class] ? info[@"sampler"] : @"";
        _guidance = json_number(info[@"guidance"]) ? json_number(info[@"guidance"]).floatValue : 1.0f;
        NSMutableDictionary<NSString *, NSNumber *> *centers = [NSMutableDictionary dictionary];
        NSDictionary *source = [info[@"voice_midi_center"] isKindOfClass:NSDictionary.class] ? info[@"voice_midi_center"] : @{};
        for (NSString *voice in source) {
            if ([voice isKindOfClass:NSString.class] && json_number(source[voice])) centers[voice] = json_number(source[voice]);
        }
        _voiceMidiCenters = centers.copy;
        NSArray *band = [info[@"register_band"] isKindOfClass:NSArray.class] ? info[@"register_band"] : @[];
        _registerBelow = band.count == 2 && json_number(band[0]) ? json_number(band[0]).floatValue : -3.0f;
        _registerAbove = band.count == 2 && json_number(band[1]) ? json_number(band[1]).floatValue : 5.0f;
        _maxPhraseSeconds = json_number(info[@"max_phrase_seconds"]) ? json_number(info[@"max_phrase_seconds"]).floatValue : 10.0f;
    }
    return self;
}
@end

@interface SBScyllasBandBundleInfo ()
- (nullable instancetype)initWithVoicesJSON:(NSDictionary *)json;
@end

@implementation SBScyllasBandBundleInfo
- (nullable instancetype)initWithVoicesJSON:(NSDictionary *)json {
    if (![json isKindOfClass:NSDictionary.class]) return nil;
    if ((self = [super init])) {
        _backend = [json[@"backend"] isKindOfClass:NSString.class] ? json[@"backend"] : @"";
        _releaseIdentifier = [json[@"release_id"] isKindOfClass:NSString.class] ? json[@"release_id"] : @"";
        _sampleRate = [json[@"sample_rate"] integerValue];
        // "delivery": {"ranges": {control: [low, high]}, "defaults": {voice: {control: value}}, "units": {control: unit}}
        NSDictionary *delivery = [json[@"delivery"] isKindOfClass:NSDictionary.class] ? json[@"delivery"] : @{};
        NSDictionary *ranges = [delivery[@"ranges"] isKindOfClass:NSDictionary.class] ? delivery[@"ranges"] : @{};
        NSDictionary *units = [delivery[@"units"] isKindOfClass:NSDictionary.class] ? delivery[@"units"] : @{};
        NSDictionary *defaults = [delivery[@"defaults"] isKindOfClass:NSDictionary.class] ? delivery[@"defaults"] : @{};
        NSMutableDictionary<SBScyllasBandDeliveryControl, SBScyllasBandDeliveryRange *> *deliveryRanges = [NSMutableDictionary dictionary];
        for (SBScyllasBandDeliveryControl control in delivery_controls()) {
            NSArray *range = [ranges[control] isKindOfClass:NSArray.class] ? ranges[control] : nil;
            NSNumber *low = range.count == 2 ? json_number(range[0]) : nil;
            NSNumber *high = range.count == 2 ? json_number(range[1]) : nil;
            const BOOL valid = low != nil && high != nil && low.floatValue <= high.floatValue;
            NSString *unit = [units[control] isKindOfClass:NSString.class]
                ? units[control] : ([control isEqualToString:SBScyllasBandDeliveryControlPitch] ? @"semitones" : @"sd");
            deliveryRanges[control] = [[SBScyllasBandDeliveryRange alloc] initWithMinimum:valid ? low.floatValue : kDeliveryMinimum
                                                                                  maximum:valid ? high.floatValue : kDeliveryMaximum
                                                                                     unit:unit];
        }
        _deliveryRanges = deliveryRanges.copy;
        NSMutableArray<SBScyllasBandVoice *> *voices = [NSMutableArray array];
        for (NSDictionary *voice in [json[@"voices"] isKindOfClass:NSArray.class] ? json[@"voices"] : @[]) {
            if (![voice isKindOfClass:NSDictionary.class] || ![voice[@"id"] isKindOfClass:NSString.class]) continue;
            NSArray *languages = [voice[@"languages"] isKindOfClass:NSArray.class] ? voice[@"languages"] : @[];
            NSString *fallback = languages.firstObject ?: @"en_us";
            NSDictionary *values = [defaults[voice[@"id"]] isKindOfClass:NSDictionary.class] ? defaults[voice[@"id"]] : @{};
            SBScyllasBandDelivery *voiceDefaults =
                [[SBScyllasBandDelivery alloc] initWithIntensity:json_number(values[SBScyllasBandDeliveryControlIntensity]) ?: @0
                                                            pace:json_number(values[SBScyllasBandDeliveryControlPace]) ?: @0
                                                           pitch:json_number(values[SBScyllasBandDeliveryControlPitch]) ?: @0];
            [voices addObject:[[SBScyllasBandVoice alloc] initWithIdentifier:voice[@"id"]
                                                                   languages:languages
                                                             defaultLanguage:[voice[@"default_language"] isKindOfClass:NSString.class]
                                                                                 ? voice[@"default_language"] : fallback
                                                            deliveryDefaults:voiceDefaults]];
        }
        _voices = voices.copy;
        _defaultVoice = [json[@"default_voice"] isKindOfClass:NSString.class] ? json[@"default_voice"] : (voices.firstObject.identifier ?: @"");
        _graphContract = [json[@"graph_contract"] isKindOfClass:NSString.class] ? json[@"graph_contract"] : @"";
        NSArray<NSString *> *styles = string_array(json[@"speech_styles"]);
        _speechStyles = styles.count ? styles : @[@"spoken"];
        _speechStylesWithoutControls = string_array(json[@"speech_styles_without_controls"]);
        NSDictionary *creak = [json[@"creak_rule"] isKindOfClass:NSDictionary.class] ? json[@"creak_rule"] : nil;
        _hasCreakRule = creak != nil;
        _creakRuleDefault = [creak[@"default"] isKindOfClass:NSNumber.class] && [creak[@"default"] boolValue];
        NSDictionary *edges = [json[@"edge_silence"] isKindOfClass:NSDictionary.class] ? json[@"edge_silence"] : nil;
        _hasEdgeSilence = edges != nil;
        _edgeSilenceDefault = [edges[@"default"] isKindOfClass:NSNumber.class] && [edges[@"default"] boolValue];
        _edgeSilenceStyles = string_array(edges[@"styles"]);
        _singing = [[SBScyllasBandSingingInfo alloc] initWithJSON:json[@"singing"]];
        if (_sampleRate <= 0 || _voices.count == 0) return nil;
    }
    return self;
}

- (nullable SBScyllasBandVoice *)voiceWithIdentifier:(NSString *)identifier {
    for (SBScyllasBandVoice *voice in self.voices) {
        if ([voice.identifier isEqualToString:identifier]) return voice;
    }
    return nil;
}
@end

@implementation SBScyllasBandRequest

- (instancetype)initWithText:(NSString *)text voiceIdentifier:(NSString *)voiceIdentifier {
    if ((self = [super init])) {
        _text = text.copy;
        _voiceIdentifier = voiceIdentifier.copy;
        _delivery = SBScyllasBandDelivery.voiceDefault;
        _speed = 1.0f;
        _normalizeText = YES;
    }
    return self;
}

- (id)copyWithZone:(NSZone *)zone {
    SBScyllasBandRequest *copy = [[SBScyllasBandRequest alloc] initWithText:self.text voiceIdentifier:self.voiceIdentifier];
    copy.language = self.language;
    copy.delivery = self.delivery;
    copy.seed = self.seed;
    copy.steps = self.steps;
    copy.speed = self.speed;
    copy.normalizeText = self.normalizeText;
    copy.style = self.style;
    return copy;
}

@end

@implementation SBScyllasBandSingRequest

- (instancetype)initWithScoreJSON:(NSString *)scoreJSON voiceIdentifier:(NSString *)voiceIdentifier {
    if ((self = [super init])) {
        _scoreJSON = scoreJSON.copy;
        _voiceIdentifier = voiceIdentifier.copy;
        _decoder = SBScyllasBandSingingDecoderDefault;
        _usesRegister = YES;
    }
    return self;
}

- (id)copyWithZone:(NSZone *)zone {
    SBScyllasBandSingRequest *copy = [[SBScyllasBandSingRequest alloc] initWithScoreJSON:self.scoreJSON voiceIdentifier:self.voiceIdentifier];
    copy.language = self.language;
    copy.seed = self.seed;
    copy.steps = self.steps;
    copy.guidance = self.guidance;
    copy.decoder = self.decoder;
    copy.decoderName = self.decoderName;
    copy.transpose = self.transpose;
    copy.usesRegister = self.usesRegister;
    return copy;
}

@end

@interface SBScyllasBandSungPhrase ()
- (instancetype)initWithSamples:(const float *)samples count:(NSInteger)count sampleRate:(NSInteger)sampleRate index:(NSInteger)index
                         phrases:(NSInteger)phrases metadata:(nullable NSDictionary *)metadata;
@end

@implementation SBScyllasBandSungPhrase
- (instancetype)initWithSamples:(const float *)samples count:(NSInteger)count sampleRate:(NSInteger)sampleRate index:(NSInteger)index
                         phrases:(NSInteger)phrases metadata:(nullable NSDictionary *)metadata {
    if ((self = [super init])) {
        _pcmFloat32Data = [NSData dataWithBytes:samples length:(NSUInteger)count * sizeof(float)];
        _sampleCount = count;
        _sampleRate = sampleRate;
        _phraseIndex = index;
        _phraseCount = phrases;
        NSDictionary *meta = [metadata isKindOfClass:NSDictionary.class] ? metadata : @{};
        _startSample = json_number(meta[@"start_sample"]).integerValue;
        _songSampleCount = json_number(meta[@"song_samples"]).integerValue;
        _text = [meta[@"text"] isKindOfClass:NSString.class] ? meta[@"text"] : @"";
    }
    return self;
}
@end

@interface SBScyllasBandAudioChunk ()
- (instancetype)initWithSamples:(const float *)samples count:(NSInteger)count sampleRate:(NSInteger)sampleRate
                          index:(NSInteger)index chunks:(NSInteger)chunks;
@end

@implementation SBScyllasBandAudioChunk
- (instancetype)initWithSamples:(const float *)samples count:(NSInteger)count sampleRate:(NSInteger)sampleRate
                          index:(NSInteger)index chunks:(NSInteger)chunks {
    if ((self = [super init])) {
        _pcmFloat32Data = [NSData dataWithBytes:samples length:(NSUInteger)count * sizeof(float)];
        _sampleCount = count;
        _sampleRate = sampleRate;
        _chunkIndex = index;
        _chunkCount = chunks;
    }
    return self;
}
@end

namespace {

struct StreamContext {
    __unsafe_unretained SBScyllasBandChunkStartedBlock chunkStarted;
    __unsafe_unretained SBScyllasBandAudioChunkBlock audioChunk;
};

int32_t forward_event(const ScyllasBandEvent *event, void *user_data) {
    auto *context = static_cast<StreamContext *>(user_data);
    @autoreleasepool {
        if (event->type == SCYLLASBAND_EVENT_CHUNK_STARTED && context->chunkStarted) {
            NSDictionary *metadata = json_object(event->metadata_json);
            NSString *text = [metadata isKindOfClass:NSDictionary.class] && [metadata[@"text"] isKindOfClass:NSString.class] ? metadata[@"text"] : nil;
            return context->chunkStarted(event->chunk_index, event->chunk_count, text) ? 0 : 1;
        }
        if (event->type == SCYLLASBAND_EVENT_AUDIO) {
            if (event->sample_count < 0 || (event->sample_count > 0 && event->samples == nullptr)) return 1;
            SBScyllasBandAudioChunk *chunk = [[SBScyllasBandAudioChunk alloc] initWithSamples:event->samples
                                                                                        count:(NSInteger)event->sample_count
                                                                                   sampleRate:event->sample_rate
                                                                                        index:event->chunk_index
                                                                                       chunks:event->chunk_count];
            return context->audioChunk(chunk) ? 0 : 1;
        }
    }
    return 0;
}

struct SingContext {
    __unsafe_unretained SBScyllasBandPhraseStartedBlock phraseStarted;
    __unsafe_unretained SBScyllasBandSungPhraseBlock phraseAudio;
};

int32_t forward_sing_event(const ScyllasBandEvent *event, void *user_data) {
    auto *context = static_cast<SingContext *>(user_data);
    @autoreleasepool {
        if (event->type == SCYLLASBAND_EVENT_CHUNK_STARTED && context->phraseStarted) {
            NSDictionary *metadata = json_object(event->metadata_json);
            NSString *text = [metadata isKindOfClass:NSDictionary.class] && [metadata[@"text"] isKindOfClass:NSString.class] ? metadata[@"text"] : nil;
            return context->phraseStarted(event->chunk_index, event->chunk_count, text) ? 0 : 1;
        }
        if (event->type == SCYLLASBAND_EVENT_AUDIO) {
            if (event->sample_count < 0 || (event->sample_count > 0 && event->samples == nullptr)) return 1;
            SBScyllasBandSungPhrase *phrase = [[SBScyllasBandSungPhrase alloc] initWithSamples:event->samples
                                                                                         count:(NSInteger)event->sample_count
                                                                                    sampleRate:event->sample_rate
                                                                                         index:event->chunk_index
                                                                                       phrases:event->chunk_count
                                                                                      metadata:json_object(event->metadata_json)];
            return context->phraseAudio(phrase) ? 0 : 1;
        }
    }
    return 0;
}

// The C request for `request`; `holder` keeps its strings alive while the request is in use.
ScyllasBandSingRequest native_sing_request(SBScyllasBandSingRequest *request, NSMutableArray *holder) {
    ScyllasBandSingRequest native;
    scyllasband_sing_request_init(&native);
    NSString *score = request.scoreJSON.copy, *voice = request.voiceIdentifier.copy, *language = request.language.copy;
    [holder addObjectsFromArray:@[score ?: @"", voice ?: @"", language ?: @""]];
    native.score_json = score.UTF8String;
    native.voice_id = voice.UTF8String;
    native.language = language.length ? language.UTF8String : nullptr;
    native.steps = static_cast<int32_t>(request.steps);
    if (request.seed != nil) {
        native.seed = request.seed.unsignedLongLongValue;
        native.has_seed = 1;
    }
    if (request.guidance != nil && std::isfinite(request.guidance.floatValue)) {
        native.guidance = request.guidance.floatValue;
        native.has_guidance = 1;
    }
    switch (request.decoder) {
        case SBScyllasBandSingingDecoderBigVGAN: native.decoder = "bigvgan"; break;
        case SBScyllasBandSingingDecoderVocos: native.decoder = "vocos"; break;
        default: native.decoder = nullptr; break;
    }
    if (request.decoderName.length) {
        NSString *name = request.decoderName.copy;
        [holder addObject:name];
        native.decoder = name.UTF8String;
    }
    native.transpose = static_cast<int32_t>(request.transpose);
    native.use_register = request.usesRegister ? 1 : 0;
    return native;
}

BOOL valid_sing_request(SBScyllasBandSingRequest *request, NSError **error) {
    if (request.scoreJSON.length == 0 || request.voiceIdentifier.length == 0) {
        return fail(error, SBScyllasBandErrorInvalidArgument, @"A score and a voice are required.");
    }
    if (request.steps < 0) return fail(error, SBScyllasBandErrorInvalidArgument, @"Steps must be zero or positive.");
    return YES;
}

}  // namespace

@implementation SBScyllasBand {
    ScyllasBandRuntime *_runtime;
}

+ (nullable NSURL *)preferredBundleURLInDirectory:(NSURL *)directory {
    NSMutableArray<NSString *> *order = [NSMutableArray array];
#if !TARGET_OS_SIMULATOR   // Core AI runs on devices only
    if (@available(iOS 27.0, macOS 27.0, visionOS 27.0, *)) [order addObject:@"coreai"];
#endif
    if (@available(iOS 18.0, macOS 15.0, visionOS 2.0, *)) [order addObject:@"coreml"];
    for (NSString *flavor in order) {
        NSURL *bundle = [directory URLByAppendingPathComponent:flavor isDirectory:YES];
        if ([NSFileManager.defaultManager fileExistsAtPath:[bundle URLByAppendingPathComponent:@"manifest.json"].path]) return bundle;
    }
    return nil;
}

- (nullable instancetype)initWithBundleURL:(NSURL *)bundleURL computeUnit:(SBScyllasBandComputeUnit)computeUnit error:(NSError **)error {
    if (!(self = [super init])) return nil;
    if (!bundleURL.isFileURL || bundleURL.path.length == 0) {
        fail(error, SBScyllasBandErrorInvalidArgument, @"The model bundle must be a file URL.");
        return nil;
    }
    ScyllasBandRuntimeOptions options{};
    options.bundle_dir = bundleURL.path.fileSystemRepresentation;
    options.threads = 0;
    options.accelerator = static_cast<ScyllasBandAccelerator>(computeUnit);
    const ScyllasBandStatus status = scyllasband_runtime_create(&options, &_runtime);
    if (status != SCYLLASBAND_OK) {
        fail(error, status == SCYLLASBAND_ERROR_INVALID_ARGUMENT ? SBScyllasBandErrorInvalidBundle : SBScyllasBandErrorRuntime,
             last_error_or(@"The Scylla's Band runtime could not load the bundle."));
        return nil;
    }
    _bundleInfo = [[SBScyllasBandBundleInfo alloc] initWithVoicesJSON:json_object(scyllasband_voices_json(_runtime))];
    if (_bundleInfo == nil) {
        fail(error, SBScyllasBandErrorInvalidBundle, @"The bundle declares no voices.");
        return nil;
    }
    _bundleURL = bundleURL.copy;
    return self;
}

- (void)dealloc {
    scyllasband_runtime_destroy(_runtime);
}

- (BOOL)warmUpWithVoice:(nullable NSString *)voiceIdentifier error:(NSError **)error {
    const ScyllasBandStatus status = scyllasband_warmup(_runtime, voiceIdentifier.UTF8String);
    return status == SCYLLASBAND_OK ? YES : fail(error, error_code(status), last_error_or(@"Warm-up failed."));
}

- (BOOL)synthesizeRequest:(SBScyllasBandRequest *)request
             chunkStarted:(nullable SBScyllasBandChunkStartedBlock)chunkStarted
               audioChunk:(SBScyllasBandAudioChunkBlock)audioChunk
                    error:(NSError **)error {
    if (request.text.length == 0 || request.voiceIdentifier.length == 0) {
        return fail(error, SBScyllasBandErrorInvalidArgument, @"Text and voice are required.");
    }
    if (!(request.speed > 0) || request.steps < 0) {
        return fail(error, SBScyllasBandErrorInvalidArgument, @"Speed must be positive and steps zero or positive.");
    }
    // No control set passes NULL: every control takes the voice's default. The C string is used below.
    __attribute__((objc_precise_lifetime)) NSString *delivery = request.delivery.specification;
    if (delivery.length == 0) delivery = nil;
    ScyllasBandRequest native;
    scyllasband_request_init(&native);
    native.text = request.text.UTF8String;
    native.voice_id = request.voiceIdentifier.UTF8String;
    native.language = request.language.UTF8String;
    native.delivery = delivery.UTF8String;
    native.speed = request.speed;
    native.steps = static_cast<int32_t>(request.steps);
    native.normalize_text = request.normalizeText ? 1 : 0;
    if (request.seed != nil) {
        native.seed = request.seed.unsignedLongLongValue;
        native.has_seed = 1;
    }
    StreamContext context{chunkStarted, audioChunk};
    NSString *style = [request.style stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet].lowercaseString;
    ScyllasBandStatus status;
    if (style.length == 0 || [style isEqualToString:@"spoken"]) {
        status = scyllasband_synthesize_stream(_runtime, &native, forward_event, &context);
    } else {
        // A style other than plain speech goes through the styled records call, as one record.
        NSMutableDictionary *record = [@{@"text": request.text, @"voice": request.voiceIdentifier} mutableCopy];
        if (request.language.length) record[@"language"] = request.language;
        if (delivery.length) record[@"delivery"] = delivery;
        NSData *data = [NSJSONSerialization dataWithJSONObject:@[record] options:0 error:nil];
        __attribute__((objc_precise_lifetime)) NSString *records = data ? [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] : nil;
        if (records == nil) return fail(error, SBScyllasBandErrorInvalidArgument, @"The request could not be encoded.");
        ScyllasBandRecordsRequest styled;
        scyllasband_records_request_init(&styled);
        styled.records_json = records.UTF8String;
        styled.speed = native.speed;
        styled.steps = native.steps;
        styled.seed = native.seed;
        styled.has_seed = native.has_seed;
        styled.normalize_text = native.normalize_text;
        status = scyllasband_synthesize_records_style_stream(_runtime, &styled, style.UTF8String, forward_event, &context);
    }
    if (status == SCYLLASBAND_OK) return YES;
    return fail(error, error_code(status), status == SCYLLASBAND_ERROR_CANCELLED ? @"Synthesis was cancelled." : last_error_or(@"Synthesis failed."));
}

- (nullable NSDictionary *)singPlanForRequest:(SBScyllasBandSingRequest *)request error:(NSError **)error {
    if (!valid_sing_request(request, error)) return nil;
    NSMutableArray *holder = [NSMutableArray array];
    const ScyllasBandSingRequest native = native_sing_request(request, holder);
    char *plan = nullptr;
    const ScyllasBandStatus status = scyllasband_sing_plan_json(_runtime, &native, &plan);
    if (status != SCYLLASBAND_OK) {
        fail(error, error_code(status), last_error_or(@"The score could not be planned."));
        return nil;
    }
    NSDictionary *out = json_object(plan);
    scyllasband_string_free(plan);
    return [out isKindOfClass:NSDictionary.class] ? out : @{};
}

- (BOOL)singRequest:(SBScyllasBandSingRequest *)request
      phraseStarted:(nullable SBScyllasBandPhraseStartedBlock)phraseStarted
        phraseAudio:(SBScyllasBandSungPhraseBlock)phraseAudio
              error:(NSError **)error {
    if (!valid_sing_request(request, error)) return NO;
    NSMutableArray *holder = [NSMutableArray array];
    const ScyllasBandSingRequest native = native_sing_request(request, holder);
    SingContext context{phraseStarted, phraseAudio};
    const ScyllasBandStatus status = scyllasband_sing_stream(_runtime, &native, forward_sing_event, &context);
    if (status == SCYLLASBAND_OK) return YES;
    return fail(error, error_code(status), status == SCYLLASBAND_ERROR_CANCELLED ? @"Singing was cancelled." : last_error_or(@"Singing failed."));
}

- (nullable SBScyllasBandAudioChunk *)singRequest:(SBScyllasBandSingRequest *)request error:(NSError **)error {
    if (!valid_sing_request(request, error)) return nil;
    NSMutableArray *holder = [NSMutableArray array];
    const ScyllasBandSingRequest native = native_sing_request(request, holder);
    ScyllasBandAudio audio{};
    const ScyllasBandStatus status = scyllasband_sing(_runtime, &native, &audio);
    if (status != SCYLLASBAND_OK) {
        fail(error, error_code(status), status == SCYLLASBAND_ERROR_CANCELLED ? @"Singing was cancelled." : last_error_or(@"Singing failed."));
        return nil;
    }
    SBScyllasBandAudioChunk *song = [[SBScyllasBandAudioChunk alloc] initWithSamples:audio.samples count:(NSInteger)audio.sample_count
                                                                          sampleRate:audio.sample_rate index:0 chunks:1];
    scyllasband_audio_free(&audio);
    return song;
}

+ (nullable NSDictionary *)parseScoreJSON:(NSString *)scoreJSON transpose:(NSInteger)transpose error:(NSError **)error {
    char *out = nullptr;
    const ScyllasBandStatus status = scyllasband_score_parse(scoreJSON.UTF8String, static_cast<int32_t>(transpose), &out);
    NSDictionary *json = out ? json_object(out) : nil;
    scyllasband_string_free(out);
    if (status == SCYLLASBAND_OK) return [json isKindOfClass:NSDictionary.class] ? json : @{};
    if (error) {
        NSMutableDictionary *info = [NSMutableDictionary dictionaryWithObject:last_error_or(@"The score is not valid.") forKey:NSLocalizedDescriptionKey];
        if ([json isKindOfClass:NSDictionary.class] && json_number(json[@"note_index"])) info[SBScyllasBandScoreNoteIndexKey] = json_number(json[@"note_index"]);
        *error = [NSError errorWithDomain:ScyllasBandErrorDomain code:error_code(status) userInfo:info];
    }
    return nil;
}

- (nullable NSDictionary *)singFitForRequest:(SBScyllasBandSingRequest *)request error:(NSError **)error {
    if (!valid_sing_request(request, error)) return nil;
    NSMutableArray *holder = [NSMutableArray array];
    const ScyllasBandSingRequest native = native_sing_request(request, holder);
    char *fit = nullptr;
    const ScyllasBandStatus status = scyllasband_sing_fit_json(_runtime, &native, &fit);
    if (status != SCYLLASBAND_OK) {
        fail(error, error_code(status), last_error_or(@"The score's range could not be measured."));
        return nil;
    }
    NSDictionary *out = json_object(fit);
    scyllasband_string_free(fit);
    return [out isKindOfClass:NSDictionary.class] ? out : @{};
}

- (nullable SBScyllasBandAudioChunk *)previewForRequest:(SBScyllasBandSingRequest *)request error:(NSError **)error {
    if (!valid_sing_request(request, error)) return nil;
    NSMutableArray *holder = [NSMutableArray array];
    const ScyllasBandSingRequest native = native_sing_request(request, holder);
    ScyllasBandAudio audio{};
    const ScyllasBandStatus status = scyllasband_sing_preview(_runtime, &native, 0, &audio);
    if (status != SCYLLASBAND_OK) {
        fail(error, error_code(status), last_error_or(@"The preview could not be made."));
        return nil;
    }
    SBScyllasBandAudioChunk *tones = [[SBScyllasBandAudioChunk alloc] initWithSamples:audio.samples count:(NSInteger)audio.sample_count
                                                                           sampleRate:audio.sample_rate index:0 chunks:1];
    scyllasband_audio_free(&audio);
    return tones;
}

- (BOOL)warmUpSingingWithVoice:(nullable NSString *)voiceIdentifier decoder:(SBScyllasBandSingingDecoder)decoder error:(NSError **)error {
    const char *name = decoder == SBScyllasBandSingingDecoderBigVGAN ? "bigvgan" : decoder == SBScyllasBandSingingDecoderVocos ? "vocos" : nullptr;
    const ScyllasBandStatus status = scyllasband_warmup_singing(_runtime, voiceIdentifier.UTF8String, name);
    return status == SCYLLASBAND_OK ? YES : fail(error, error_code(status), last_error_or(@"Singing warm-up failed."));
}

- (BOOL)setCreakRule:(SBScyllasBandRuleSetting)setting error:(NSError **)error {
    const ScyllasBandStatus status = scyllasband_set_creak_rule(_runtime, static_cast<int32_t>(setting));
    return status == SCYLLASBAND_OK ? YES : fail(error, error_code(status), last_error_or(@"The creak rule could not be set."));
}

- (BOOL)setEdgeSilence:(SBScyllasBandRuleSetting)setting error:(NSError **)error {
    const ScyllasBandStatus status = scyllasband_set_edge_silence(_runtime, static_cast<int32_t>(setting));
    return status == SCYLLASBAND_OK ? YES : fail(error, error_code(status), last_error_or(@"The edge-silence rule could not be set."));
}

- (void)requestCancellation {
    scyllasband_cancel(_runtime);
}

@end
