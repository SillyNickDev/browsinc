#pragma warning disable CA1416  // Windows-only APIs — module ships for Windows only.

using Microsoft.Extensions.Logging;
using VRCFaceTracking;
using VRCFaceTracking.Core.Library;
using VRCFaceTracking.Core.Params.Expressions;

namespace BrowSyncModule;

/// <summary>
/// BrowSync VRCFT Module — inferred eyebrow tracking.
///
/// Thin pipe between VRCFT and the Python inference server:
///   - Sends eye/face tracker data as WebSocket frame messages
///   - Applies inferred brow AUs to UnifiedTracking.Data.Shapes
///
/// All inference, head motion, mic prosody, and ML run in the Python server.
/// Update() never blocks or sleeps — VRCFT drives the cadence.
/// </summary>
public class BrowSyncModule : ExtTrackingModule
{
    public override (bool SupportsEye, bool SupportsExpression) Supported => (false, true);

    internal static ILogger? Log;

    private BrowSyncClient? _client;
    private BrowSyncConfig _config = BrowSyncConfig.Load();
    private long _statusRefreshTick;
    private long _lastUpdateTick;
    private string _lastStatusLine = string.Empty;
    private ModuleState _lastLoggedStatus = (ModuleState)(-1);

    private readonly BlinkDetector _blinkLeft = new();
    private readonly BlinkDetector _blinkRight = new();

    // Current applied brow values, so output can be faded rather than snapped.
    private BrowOutputValues _applied = BrowOutputValues.Zero;

    /// <summary>
    /// Seconds to fade brows to neutral when output stops being available
    /// (disconnect, server stall, or noise_only). Snapping straight to zero
    /// reads as a visible twitch on the avatar; the Python side already
    /// crossfades its own mode transitions over 150ms, so this matches.
    /// </summary>
    private const float FadeOutSeconds = 0.2f;

    // Cached expression indices — avoid repeated enum casts in the hot path
    private static readonly int JawOpenIdx = (int)UnifiedExpressions.JawOpen;
    private static readonly int LipCornerPullLeftIdx = (int)UnifiedExpressions.MouthCornerPullLeft;
    private static readonly int LipCornerPullRightIdx = (int)UnifiedExpressions.MouthCornerPullRight;
    private static readonly int LipCornerDepressorLeftIdx = (int)UnifiedExpressions.MouthFrownLeft;
    private static readonly int LipCornerDepressorRightIdx = (int)UnifiedExpressions.MouthFrownRight;
    private static readonly int CheekPuffLeftIdx = (int)UnifiedExpressions.CheekPuffLeft;
    private static readonly int CheekPuffRightIdx = (int)UnifiedExpressions.CheekPuffRight;
    private static readonly int CheekRaiserLeftIdx = (int)UnifiedExpressions.CheekSquintLeft;
    private static readonly int CheekRaiserRightIdx = (int)UnifiedExpressions.CheekSquintRight;
    private static readonly int LipStretchLeftIdx = (int)UnifiedExpressions.MouthStretchLeft;
    private static readonly int LipStretchRightIdx = (int)UnifiedExpressions.MouthStretchRight;
    private static readonly int MouthClosedIdx = (int)UnifiedExpressions.MouthClosed;
    private static readonly int TongueOutIdx = (int)UnifiedExpressions.TongueOut;
    private static readonly int EyeWideLeftIdx = (int)UnifiedExpressions.EyeWideLeft;
    private static readonly int EyeWideRightIdx = (int)UnifiedExpressions.EyeWideRight;
    private static readonly int EyeSquintLeftIdx = (int)UnifiedExpressions.EyeSquintLeft;
    private static readonly int EyeSquintRightIdx = (int)UnifiedExpressions.EyeSquintRight;

    private static readonly int BrowInnerUpLeftIdx = (int)UnifiedExpressions.BrowInnerUpLeft;
    private static readonly int BrowInnerUpRightIdx = (int)UnifiedExpressions.BrowInnerUpRight;
    private static readonly int BrowOuterUpLeftIdx = (int)UnifiedExpressions.BrowOuterUpLeft;
    private static readonly int BrowOuterUpRightIdx = (int)UnifiedExpressions.BrowOuterUpRight;
    private static readonly int BrowLowererLeftIdx = (int)UnifiedExpressions.BrowLowererLeft;
    private static readonly int BrowLowererRightIdx = (int)UnifiedExpressions.BrowLowererRight;
    private static readonly int BrowPinchLeftIdx = (int)UnifiedExpressions.BrowPinchLeft;
    private static readonly int BrowPinchRightIdx = (int)UnifiedExpressions.BrowPinchRight;

    // ---------------------------------------------------------------------------
    // Lifecycle
    // ---------------------------------------------------------------------------

    public override (bool eyeSuccess, bool expressionSuccess) Initialize(
        bool eyeAvailable,
        bool expressionAvailable)
    {
        Log = Logger;
        _config = BrowSyncConfig.Load();

        // Read from the assembly rather than a literal — the hardcoded string
        // said v0.3.0 while the csproj said 0.3.0 and the project itself was on
        // 0.2.x, so the logged version meant nothing.
        var version = GetType().Assembly.GetName().Version?.ToString(3) ?? "unknown";
        Log?.LogInformation(
            $"[BrowSync] Initializing v{version} → ws://{_config.Host}:{_config.Port}");

        ModuleInformation.Name = "BrowSync — Inferred Brow Tracking";

        var logoStream = GetType()
            .Assembly
            .GetManifestResourceStream("BrowSyncModule.Assets.browsync_logo.png");
        if (logoStream is not null)
            ModuleInformation.StaticImages = new List<Stream> { logoStream };

        _client = new BrowSyncClient(_config.Host, _config.Port, _config.MaxSendFps);
        _client.Start();

        // Non-blocking — connection completes in the background WS thread
        Log?.LogInformation("[BrowSync] Background connection started.");

        // VRCFT grants a capability to the FIRST module that claims it:
        //   expressionAvailable = ExpressionStatus == ModuleState.Uninitialized
        // With Project Babble (lower face) or any other expression module
        // loaded first, BrowSync sees expressionAvailable == false.
        //
        // Claiming expression regardless is intentional and safe here. BrowSync
        // only ever writes the eight brow shapes, and neither Babble (mouth /
        // lower face) nor ETVR (eyes) produces brow data, so there is nothing
        // to contend with. What matters is that Update() keeps being called.
        if (!expressionAvailable)
        {
            Log?.LogInformation(
                "[BrowSync] Another module already owns expression tracking. "
                + "BrowSync only writes the 8 brow shapes, so this is expected "
                + "and they do not conflict.");
        }

        Log?.LogInformation(
            $"[BrowSync] VRCFT offered eyeAvailable={eyeAvailable}, "
            + $"expressionAvailable={expressionAvailable}");

        return (eyeSuccess: false, expressionSuccess: true);
    }

    public override void Update()
    {
        // NOTE: deliberately NOT gated on `Status == ModuleState.Active`.
        //
        // VRCFT sets a module to Idle when it could not claim the capability it
        // asked for, but it keeps calling Update() anyway. The old early-return
        // meant that on any setup where another module already owned expression,
        // BrowSync silently wrote nothing forever — while its WebSocket stayed
        // connected and the Python TUI kept showing brow values streaming out.
        // That looks exactly like "the model works but the avatar never moves".
        if (Status == ModuleState.Uninitialized)
            return;

        LogStatusTransition();

        var client = _client;
        if (client is null)
            return;

        var now = Environment.TickCount64;
        var dt = _lastUpdateTick == 0 ? 1f / 90f : (now - _lastUpdateTick) / 1000f;
        _lastUpdateTick = now;
        dt = Math.Clamp(dt, 0.001f, 0.1f);

        // Push tracker data to Python server (rate-limited inside client)
        client.TryEnqueueFrame(CollectInputs(dt), DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());

        // Apply latest server outputs.
        // TryGetOutputSnapshot returns false once output goes stale, which the
        // client decides on a timeout. Without that timeout, a server whose
        // inference thread stalled while the socket stayed open would leave the
        // last received values applied forever — brows frozen mid-expression
        // with no indication anything was wrong.
        if (client.TryGetOutputSnapshot(out var outputs, out var mode) && mode != "noise_only")
            _applied = outputs;
        else
            _applied = FadeToward(_applied, BrowOutputValues.Zero, dt / FadeOutSeconds);

        ApplyToUnifiedTracking(_applied);

        RefreshModuleStatus(client);
    }

    /// <summary>
    /// Log the module state the first time it is seen. Makes "why is nothing
    /// reaching the avatar" answerable from the VRCFT log instead of guesswork.
    /// </summary>
    private void LogStatusTransition()
    {
        if (Status == _lastLoggedStatus) return;
        _lastLoggedStatus = Status;
        Log?.LogInformation(
            $"[BrowSync] Module state -> {Status}. Writing brow shapes "
            + $"(indices {BrowInnerUpLeftIdx}-{BrowPinchRightIdx}) regardless of state.");
    }

    private static BrowOutputValues FadeToward(BrowOutputValues from, BrowOutputValues to, float t)
    {
        t = Math.Clamp(t, 0f, 1f);
        static float L(float a, float b, float t) => a + (b - a) * t;
        return new BrowOutputValues(
            L(from.BrowInnerUpLeft, to.BrowInnerUpLeft, t),
            L(from.BrowInnerUpRight, to.BrowInnerUpRight, t),
            L(from.BrowOuterUpLeft, to.BrowOuterUpLeft, t),
            L(from.BrowOuterUpRight, to.BrowOuterUpRight, t),
            L(from.BrowLowererLeft, to.BrowLowererLeft, t),
            L(from.BrowLowererRight, to.BrowLowererRight, t),
            L(from.BrowPinchLeft, to.BrowPinchLeft, t),
            L(from.BrowPinchRight, to.BrowPinchRight, t));
    }

    public override void Teardown()
    {
        Log?.LogInformation("[BrowSync] Tearing down.");
        ZeroBrows();
        _applied = BrowOutputValues.Zero;
        _blinkLeft.Reset();
        _blinkRight.Reset();
        _client?.Stop();
        _client = null;
    }

    // ---------------------------------------------------------------------------
    // Status line in VRCFT module list
    // ---------------------------------------------------------------------------

    private void RefreshModuleStatus(BrowSyncClient client)
    {
        var now = Environment.TickCount64;
        if (now - _statusRefreshTick < 500) return;
        _statusRefreshTick = now;

        var line = client.State switch
        {
            WsConnectionState.Disconnected => "BrowSync — disconnected (retrying…)",
            WsConnectionState.Connecting => "BrowSync — connecting…",
            _ => $"BrowSync — {client.Status.SummaryLine}",
        };

        // Only write when the text actually changes. Reassigning
        // ModuleInformation.Name unconditionally allocated a string every 500ms
        // and pushed a UI update into VRCFT for output that was usually identical.
        if (!string.Equals(line, _lastStatusLine, StringComparison.Ordinal))
        {
            _lastStatusLine = line;
            ModuleInformation.Name = line;
        }
    }

    // ---------------------------------------------------------------------------
    // Input collection (no allocations)
    // ---------------------------------------------------------------------------

    private TrackerInputs CollectInputs(float dtSeconds)
    {
        var eye = UnifiedTracking.Data.Eye;
        var left = eye.Left;
        var right = eye.Right;
        var shapes = UnifiedTracking.Data.Shapes;

        float W(int idx) =>
            idx >= 0 && idx < shapes.Length ? Math.Clamp(shapes[idx].Weight, 0f, 1f) : 0f;

        var opennessLeft = Math.Clamp(left.Openness, 0f, 1f);
        var opennessRight = Math.Clamp(right.Openness, 0f, 1f);

        var jawOpen = W(JawOpenIdx);

        // Actual mouth aperture: the jaw can be open while the lips stay sealed,
        // which is what MouthClosed encodes. This previously passed JawOpen for
        // both fields, so MouthOpen was a byte-for-byte duplicate of JawOpen and
        // one of the 52 model inputs carried no independent information.
        var mouthOpen = Math.Clamp(jawOpen * (1f - W(MouthClosedIdx)), 0f, 1f);

        return new TrackerInputs(
            opennessLeft,
            opennessRight,
            W(EyeWideLeftIdx),
            W(EyeWideRightIdx),
            W(EyeSquintLeftIdx),
            W(EyeSquintRightIdx),
            Math.Clamp(left.Gaze.y, -1f, 1f),
            Math.Clamp(right.Gaze.y, -1f, 1f),
            Math.Clamp(left.Gaze.x, -1f, 1f),
            Math.Clamp(right.Gaze.x, -1f, 1f),
            _blinkLeft.Update(opennessLeft, dtSeconds),
            _blinkRight.Update(opennessRight, dtSeconds),
            jawOpen,
            W(LipCornerPullLeftIdx),
            W(LipCornerPullRightIdx),
            W(LipCornerDepressorLeftIdx),
            W(LipCornerDepressorRightIdx),
            W(CheekPuffLeftIdx),
            W(CheekPuffRightIdx),
            W(CheekRaiserLeftIdx),
            W(CheekRaiserRightIdx),
            W(LipStretchLeftIdx),
            W(LipStretchRightIdx),
            mouthOpen,
            W(TongueOutIdx));
    }

    // ---------------------------------------------------------------------------
    // UnifiedTracking writes
    // ---------------------------------------------------------------------------

    private static void ApplyToUnifiedTracking(BrowOutputValues o)
    {
        var shapes = UnifiedTracking.Data.Shapes;
        shapes[BrowInnerUpLeftIdx].Weight = Clamp(o.BrowInnerUpLeft);
        shapes[BrowInnerUpRightIdx].Weight = Clamp(o.BrowInnerUpRight);
        shapes[BrowOuterUpLeftIdx].Weight = Clamp(o.BrowOuterUpLeft);
        shapes[BrowOuterUpRightIdx].Weight = Clamp(o.BrowOuterUpRight);
        shapes[BrowLowererLeftIdx].Weight = Clamp(o.BrowLowererLeft);
        shapes[BrowLowererRightIdx].Weight = Clamp(o.BrowLowererRight);
        shapes[BrowPinchLeftIdx].Weight = Clamp(o.BrowPinchLeft);
        shapes[BrowPinchRightIdx].Weight = Clamp(o.BrowPinchRight);
    }

    private static void ZeroBrows()
    {
        var shapes = UnifiedTracking.Data.Shapes;
        shapes[BrowInnerUpLeftIdx].Weight = 0f;
        shapes[BrowInnerUpRightIdx].Weight = 0f;
        shapes[BrowOuterUpLeftIdx].Weight = 0f;
        shapes[BrowOuterUpRightIdx].Weight = 0f;
        shapes[BrowLowererLeftIdx].Weight = 0f;
        shapes[BrowLowererRightIdx].Weight = 0f;
        shapes[BrowPinchLeftIdx].Weight = 0f;
        shapes[BrowPinchRightIdx].Weight = 0f;
    }

    private static float Clamp(float v) => Math.Clamp(v, 0f, 1f);
}
