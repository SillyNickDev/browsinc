#pragma warning disable CA1416  // Windows-only APIs — module ships for Windows only.

using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.Extensions.Logging;
using VRCFaceTracking;
using VRCFaceTracking.Core.Library;
using VRCFaceTracking.Core.Params.Expressions;

namespace BrowSyncModule;

/// <summary>
/// BrowSync VRCFT Module — inferred eyebrow tracking.
///
/// Responsibilities (and nothing more):
///   1. Send the current VRCFT eye and lower-face expression data to the
///      BrowSync Python inference server as "frame" WebSocket messages.
///      This drives server-side inference and enables training data recording.
///   2. Receive inferred brow AU values from the server and write them to
///      UnifiedTracking.Data.Shapes so VRCFT forwards them to VRChat via OSC.
///
/// Head motion, mic prosody, ML inference, and all other processing live
/// entirely in the Python server — this module is intentionally thin.
///
/// Mode awareness: when the server reports "noise_only" (no active tracking
/// sources), brows are zeroed rather than applying the anti-freeze noise.
/// </summary>
public class BrowSyncModule : ExtTrackingModule
{
    public override (bool SupportsEye, bool SupportsExpression) Supported => (false, true);

    internal static ILogger? Log;

    private const string DefaultHost = "localhost";
    private const int    DefaultPort = 7720;

    private static readonly TimeSpan InitTimeout = TimeSpan.FromSeconds(8);

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    private BrowSyncClient? _client;

    // ---------------------------------------------------------------------------
    // Lifecycle
    // ---------------------------------------------------------------------------

    public override (bool eyeSuccess, bool expressionSuccess) Initialize(
        bool eyeAvailable,
        bool expressionAvailable)
    {
        Log = Logger;
        Log?.LogInformation("[BrowSync] Initializing BrowSync module v0.2.0");

        ModuleInformation.Name = "BrowSync — Inferred Brow Tracking";

        var logoStream = GetType()
            .Assembly
            .GetManifestResourceStream("BrowSyncModule.Assets.browsync_logo.png");
        if (logoStream is not null)
            ModuleInformation.StaticImages = new List<Stream> { logoStream };

        _client = new BrowSyncClient(DefaultHost, DefaultPort);
        _client.Start();

        var deadline = DateTime.UtcNow + InitTimeout;
        while (DateTime.UtcNow < deadline)
        {
            if (_client.State == WsConnectionState.Connected) break;
            Thread.Sleep(200);
        }

        if (_client.State == WsConnectionState.Connected)
            Log?.LogInformation("[BrowSync] Connected to Python inference server.");
        else
            Log?.LogWarning(
                "[BrowSync] Could not connect at startup. " +
                $"Start ws_server/server.py on port {DefaultPort}. Retrying in background.");

        return (eyeSuccess: false, expressionSuccess: true);
    }

    public override void Update()
    {
        if (Status != ModuleState.Active)
        {
            Thread.Sleep(10);
            return;
        }

        // Send current VRCFT eye/face data to the Python server for inference.
        SendInputFrame();

        // Apply latest inference outputs (zero in noise_only — no real tracking sources).
        var outputs = _client?.LatestOutputs;
        var mode    = _client?.LastMode ?? "disconnected";

        if (outputs is not null && mode != "noise_only")
            ApplyToUnifiedTracking(outputs);
        else
            ZeroBrows();

        Thread.Sleep(11);   // cap at ~90fps to match server clock
    }

    public override void Teardown()
    {
        Log?.LogInformation("[BrowSync] Tearing down.");
        ZeroBrows();
        _client?.Stop();
        _client = null;
    }

    // ---------------------------------------------------------------------------
    // Input frame — sends VRCFT eye/face data to the Python server
    // ---------------------------------------------------------------------------

    private void SendInputFrame()
    {
        if (_client?.State != WsConnectionState.Connected) return;

        try
        {
            var message = new InputFrameMessage
            {
                Timestamp = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(),
                Inputs    = CollectInputs(),
            };
            _client.TryEnqueueFrame(JsonSerializer.Serialize(message, JsonOpts));
        }
        catch (Exception ex)
        {
            Log?.LogDebug($"[BrowSync] SendInputFrame error: {ex.Message}");
        }
    }

    /// <summary>
    /// Reads VRCFT eye and lower-face data into the feature dict the Python
    /// server expects (schema.py feature names).
    ///
    /// Not all schema.py names map 1-to-1 to VRCFT enum members:
    ///   BlinkLeft/Right       → derived from 1 - eye.Openness
    ///   LipCornerPull         → MouthCornerPull
    ///   LipCornerDepressor    → MouthFrown
    ///   CheekRaiser           → CheekSquint
    ///   LipStretch            → MouthStretch
    ///   MouthOpen             → JawOpen (best available proxy)
    ///   EyeLidTightener       → 0 (no VRCFT equivalent)
    ///
    /// Head motion features are handled entirely by the Python server's own
    /// OpenVR tracker — this module intentionally sends eye/face only.
    /// </summary>
    private static Dictionary<string, float> CollectInputs()
    {
        var eye   = UnifiedTracking.Data.Eye;
        var left  = eye.Left;
        var right = eye.Right;

        return new Dictionary<string, float>(27)
        {
            ["EyeOpenessLeft"]  = Math.Clamp(left.Openness,  0f, 1f),
            ["EyeOpenessRight"] = Math.Clamp(right.Openness, 0f, 1f),

            ["EyeWideLeft"]    = W(UnifiedExpressions.EyeWideLeft),
            ["EyeWideRight"]   = W(UnifiedExpressions.EyeWideRight),
            ["EyeSquintLeft"]  = W(UnifiedExpressions.EyeSquintLeft),
            ["EyeSquintRight"] = W(UnifiedExpressions.EyeSquintRight),
            ["EyeLidTightenerLeft"]  = 0f,
            ["EyeLidTightenerRight"] = 0f,

            ["GazeVerticalLeft"]    = Math.Clamp(left.Gaze.y,  -1f, 1f),
            ["GazeVerticalRight"]   = Math.Clamp(right.Gaze.y, -1f, 1f),
            ["GazeHorizontalLeft"]  = Math.Clamp(left.Gaze.x,  -1f, 1f),
            ["GazeHorizontalRight"] = Math.Clamp(right.Gaze.x, -1f, 1f),

            ["BlinkLeft"]  = Math.Clamp(1f - left.Openness,  0f, 1f),
            ["BlinkRight"] = Math.Clamp(1f - right.Openness, 0f, 1f),

            ["JawOpen"]               = W(UnifiedExpressions.JawOpen),
            ["LipCornerPullLeft"]     = W(UnifiedExpressions.MouthCornerPullLeft),
            ["LipCornerPullRight"]    = W(UnifiedExpressions.MouthCornerPullRight),
            ["LipCornerDepressorLeft"]  = W(UnifiedExpressions.MouthFrownLeft),
            ["LipCornerDepressorRight"] = W(UnifiedExpressions.MouthFrownRight),
            ["CheekPuffLeft"]    = W(UnifiedExpressions.CheekPuffLeft),
            ["CheekPuffRight"]   = W(UnifiedExpressions.CheekPuffRight),
            ["CheekRaiserLeft"]  = W(UnifiedExpressions.CheekSquintLeft),
            ["CheekRaiserRight"] = W(UnifiedExpressions.CheekSquintRight),
            ["LipStretchLeft"]   = W(UnifiedExpressions.MouthStretchLeft),
            ["LipStretchRight"]  = W(UnifiedExpressions.MouthStretchRight),
            ["MouthOpen"]        = W(UnifiedExpressions.JawOpen),
            ["TongueOut"]        = W(UnifiedExpressions.TongueOut),
        };
    }

    private static float W(UnifiedExpressions expr)
    {
        var shapes = UnifiedTracking.Data.Shapes;
        var idx    = (int)expr;
        if (idx < 0 || idx >= shapes.Length) return 0f;
        return Math.Clamp(shapes[idx].Weight, 0f, 1f);
    }

    // ---------------------------------------------------------------------------
    // UnifiedTracking writes
    // ---------------------------------------------------------------------------

    private static void ApplyToUnifiedTracking(BrowOutputs o)
    {
        var shapes = UnifiedTracking.Data.Shapes;
        shapes[(int)UnifiedExpressions.BrowInnerUpLeft].Weight  = Clamp(o.BrowInnerUpLeft);
        shapes[(int)UnifiedExpressions.BrowInnerUpRight].Weight = Clamp(o.BrowInnerUpRight);
        shapes[(int)UnifiedExpressions.BrowOuterUpLeft].Weight  = Clamp(o.BrowOuterUpLeft);
        shapes[(int)UnifiedExpressions.BrowOuterUpRight].Weight = Clamp(o.BrowOuterUpRight);
        shapes[(int)UnifiedExpressions.BrowLowererLeft].Weight  = Clamp(o.BrowLowererLeft);
        shapes[(int)UnifiedExpressions.BrowLowererRight].Weight = Clamp(o.BrowLowererRight);
        shapes[(int)UnifiedExpressions.BrowPinchLeft].Weight    = Clamp(o.BrowPinchLeft);
        shapes[(int)UnifiedExpressions.BrowPinchRight].Weight   = Clamp(o.BrowPinchRight);
    }

    private static void ZeroBrows()
    {
        var shapes = UnifiedTracking.Data.Shapes;
        shapes[(int)UnifiedExpressions.BrowInnerUpLeft].Weight  = 0f;
        shapes[(int)UnifiedExpressions.BrowInnerUpRight].Weight = 0f;
        shapes[(int)UnifiedExpressions.BrowOuterUpLeft].Weight  = 0f;
        shapes[(int)UnifiedExpressions.BrowOuterUpRight].Weight = 0f;
        shapes[(int)UnifiedExpressions.BrowLowererLeft].Weight  = 0f;
        shapes[(int)UnifiedExpressions.BrowLowererRight].Weight = 0f;
        shapes[(int)UnifiedExpressions.BrowPinchLeft].Weight    = 0f;
        shapes[(int)UnifiedExpressions.BrowPinchRight].Weight   = 0f;
    }

    private static float Clamp(float v) => Math.Clamp(v, 0f, 1f);
}
