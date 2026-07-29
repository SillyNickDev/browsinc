namespace BrowSyncModule;

/// <summary>Eight brow AU values in [0, 1]. Struct avoids per-frame heap allocations.</summary>
internal readonly struct BrowOutputValues
{
    public readonly float BrowInnerUpLeft;
    public readonly float BrowInnerUpRight;
    public readonly float BrowOuterUpLeft;
    public readonly float BrowOuterUpRight;
    public readonly float BrowLowererLeft;
    public readonly float BrowLowererRight;
    public readonly float BrowPinchLeft;
    public readonly float BrowPinchRight;

    public BrowOutputValues(
        float innerUpL, float innerUpR, float outerUpL, float outerUpR,
        float lowererL, float lowererR, float pinchL, float pinchR)
    {
        BrowInnerUpLeft  = innerUpL;
        BrowInnerUpRight = innerUpR;
        BrowOuterUpLeft  = outerUpL;
        BrowOuterUpRight = outerUpR;
        BrowLowererLeft  = lowererL;
        BrowLowererRight = lowererR;
        BrowPinchLeft    = pinchL;
        BrowPinchRight   = pinchR;
    }

    public static BrowOutputValues Zero => default;
}

/// <summary>Snapshot of Python server health from get_status / brow push metadata.</summary>
internal sealed class ServerStatus
{
    public string Mode { get; set; } = "disconnected";
    public bool HeadTracking { get; set; }
    public bool MicActive { get; set; }
    public bool ModelLoaded { get; set; }
    public string CalibrationPhase { get; set; } = "unknown";
    public bool HeadCalibrated { get; set; }
    public long FramesReceived { get; set; }

    public string SummaryLine =>
        $"{Mode} | model:{(ModelLoaded ? "on" : "off")} head:{(HeadTracking ? "on" : "off")} mic:{(MicActive ? "on" : "off")} cal:{CalibrationPhase}";
}
