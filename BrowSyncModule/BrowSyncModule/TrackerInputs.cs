namespace BrowSyncModule;

/// <summary>
/// Eye + lower-face features collected from VRCFT each update.
/// </summary>
internal readonly struct TrackerInputs
{
    public readonly float EyeOpenessLeft;
    public readonly float EyeOpenessRight;
    public readonly float EyeWideLeft;
    public readonly float EyeWideRight;
    public readonly float EyeSquintLeft;
    public readonly float EyeSquintRight;
    public readonly float GazeVerticalLeft;
    public readonly float GazeVerticalRight;
    public readonly float GazeHorizontalLeft;
    public readonly float GazeHorizontalRight;
    public readonly float BlinkLeft;
    public readonly float BlinkRight;
    public readonly float JawOpen;
    public readonly float LipCornerPullLeft;
    public readonly float LipCornerPullRight;
    public readonly float LipCornerDepressorLeft;
    public readonly float LipCornerDepressorRight;
    public readonly float CheekPuffLeft;
    public readonly float CheekPuffRight;
    public readonly float CheekRaiserLeft;
    public readonly float CheekRaiserRight;
    public readonly float LipStretchLeft;
    public readonly float LipStretchRight;
    public readonly float MouthOpen;
    public readonly float TongueOut;

    public TrackerInputs(
        float eyeOpenessLeft, float eyeOpenessRight,
        float eyeWideLeft, float eyeWideRight,
        float eyeSquintLeft, float eyeSquintRight,
        float gazeVerticalLeft, float gazeVerticalRight,
        float gazeHorizontalLeft, float gazeHorizontalRight,
        float blinkLeft, float blinkRight,
        float jawOpen,
        float lipCornerPullLeft, float lipCornerPullRight,
        float lipCornerDepressorLeft, float lipCornerDepressorRight,
        float cheekPuffLeft, float cheekPuffRight,
        float cheekRaiserLeft, float cheekRaiserRight,
        float lipStretchLeft, float lipStretchRight,
        float mouthOpen, float tongueOut)
    {
        EyeOpenessLeft = eyeOpenessLeft;
        EyeOpenessRight = eyeOpenessRight;
        EyeWideLeft = eyeWideLeft;
        EyeWideRight = eyeWideRight;
        EyeSquintLeft = eyeSquintLeft;
        EyeSquintRight = eyeSquintRight;
        GazeVerticalLeft = gazeVerticalLeft;
        GazeVerticalRight = gazeVerticalRight;
        GazeHorizontalLeft = gazeHorizontalLeft;
        GazeHorizontalRight = gazeHorizontalRight;
        BlinkLeft = blinkLeft;
        BlinkRight = blinkRight;
        JawOpen = jawOpen;
        LipCornerPullLeft = lipCornerPullLeft;
        LipCornerPullRight = lipCornerPullRight;
        LipCornerDepressorLeft = lipCornerDepressorLeft;
        LipCornerDepressorRight = lipCornerDepressorRight;
        CheekPuffLeft = cheekPuffLeft;
        CheekPuffRight = cheekPuffRight;
        CheekRaiserLeft = cheekRaiserLeft;
        CheekRaiserRight = cheekRaiserRight;
        LipStretchLeft = lipStretchLeft;
        LipStretchRight = lipStretchRight;
        MouthOpen = mouthOpen;
        TongueOut = tongueOut;
    }
}
