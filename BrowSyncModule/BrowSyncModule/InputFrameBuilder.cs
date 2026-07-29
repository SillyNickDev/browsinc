using System.Buffers;
using System.Text.Json;

namespace BrowSyncModule;

/// <summary>
/// Serialises tracker inputs to the Python server's frame JSON without Dictionary allocations.
/// </summary>
internal static class InputFrameBuilder
{
    private static readonly byte[] PingBytes = "{\"type\":\"ping\"}"u8.ToArray();
    private static readonly byte[] GetStatusBytes = "{\"type\":\"get_status\"}"u8.ToArray();
    private static readonly byte[] GetCalibrationBytes = "{\"type\":\"get_calibration\"}"u8.ToArray();
    private static readonly byte[] RecalibrateAllBytes = "{\"type\":\"recalibrate\",\"target\":\"all\"}"u8.ToArray();

    public static ReadOnlyMemory<byte> PingJson => PingBytes;
    public static ReadOnlyMemory<byte> GetStatusJson => GetStatusBytes;
    public static ReadOnlyMemory<byte> GetCalibrationJson => GetCalibrationBytes;
    public static ReadOnlyMemory<byte> RecalibrateAllJson => RecalibrateAllBytes;

    // BuildFrameJson runs on VRCFT's Update thread at up to 90Hz. It used to
    // allocate a fresh ArrayBufferWriter and Utf8JsonWriter on every call — two
    // objects plus the writer's internal buffer, ~90 times a second, all
    // immediately garbage. Both are reusable, so they are cached per thread and
    // reset instead. [ThreadStatic] rather than a plain static because nothing
    // in the type system pins this to a single caller thread.
    [ThreadStatic] private static ArrayBufferWriter<byte>? _bufferWriter;
    [ThreadStatic] private static Utf8JsonWriter? _jsonWriter;

    public static (byte[] Buffer, int Length) BuildFrameJson(long timestampMs, TrackerInputs inputs)
    {
        var abw = _bufferWriter ??= new ArrayBufferWriter<byte>(1024);
        abw.Clear();

        var writer = _jsonWriter;
        if (writer is null)
            writer = _jsonWriter = new Utf8JsonWriter(abw);
        else
            writer.Reset(abw);

        writer.WriteStartObject();
        writer.WriteString("type", "frame");
        writer.WriteNumber("ts", timestampMs);
        writer.WritePropertyName("inputs");
        writer.WriteStartObject();

        WriteInput(writer, "EyeOpenessLeft", inputs.EyeOpenessLeft);
        WriteInput(writer, "EyeOpenessRight", inputs.EyeOpenessRight);
        WriteInput(writer, "EyeWideLeft", inputs.EyeWideLeft);
        WriteInput(writer, "EyeWideRight", inputs.EyeWideRight);
        WriteInput(writer, "EyeSquintLeft", inputs.EyeSquintLeft);
        WriteInput(writer, "EyeSquintRight", inputs.EyeSquintRight);
        // Unified Expressions has no distinct lid-tightener shape, so these stay
        // zero. That is intentional and matches the training data: no synthetic
        // expression state sets EyeLidTightener either, so the feature is
        // consistently zero on both sides of the pipeline. Deriving a value here
        // without also generating it in data/synthetic/generate_synthetic.py
        // would introduce a train/serve mismatch.
        WriteInput(writer, "EyeLidTightenerLeft", 0f);
        WriteInput(writer, "EyeLidTightenerRight", 0f);
        WriteInput(writer, "GazeVerticalLeft", inputs.GazeVerticalLeft);
        WriteInput(writer, "GazeVerticalRight", inputs.GazeVerticalRight);
        WriteInput(writer, "GazeHorizontalLeft", inputs.GazeHorizontalLeft);
        WriteInput(writer, "GazeHorizontalRight", inputs.GazeHorizontalRight);
        WriteInput(writer, "BlinkLeft", inputs.BlinkLeft);
        WriteInput(writer, "BlinkRight", inputs.BlinkRight);
        WriteInput(writer, "JawOpen", inputs.JawOpen);
        WriteInput(writer, "LipCornerPullLeft", inputs.LipCornerPullLeft);
        WriteInput(writer, "LipCornerPullRight", inputs.LipCornerPullRight);
        WriteInput(writer, "LipCornerDepressorLeft", inputs.LipCornerDepressorLeft);
        WriteInput(writer, "LipCornerDepressorRight", inputs.LipCornerDepressorRight);
        WriteInput(writer, "CheekPuffLeft", inputs.CheekPuffLeft);
        WriteInput(writer, "CheekPuffRight", inputs.CheekPuffRight);
        WriteInput(writer, "CheekRaiserLeft", inputs.CheekRaiserLeft);
        WriteInput(writer, "CheekRaiserRight", inputs.CheekRaiserRight);
        WriteInput(writer, "LipStretchLeft", inputs.LipStretchLeft);
        WriteInput(writer, "LipStretchRight", inputs.LipStretchRight);
        WriteInput(writer, "MouthOpen", inputs.MouthOpen);
        WriteInput(writer, "TongueOut", inputs.TongueOut);

        writer.WriteEndObject();
        writer.WriteEndObject();
        writer.Flush();

        var written = abw.WrittenSpan;
        var buffer = ArrayPool<byte>.Shared.Rent(written.Length);
        written.CopyTo(buffer);
        return (buffer, written.Length);
    }

    private static void WriteInput(Utf8JsonWriter writer, string name, float value)
    {
        writer.WritePropertyName(name);
        writer.WriteNumberValue(value);
    }
}
