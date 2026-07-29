using System.Text.Json;

namespace BrowSyncModule;

/// <summary>
/// Runtime settings for the VRCFT client. Loaded from config.json when present.
/// </summary>
internal sealed class BrowSyncConfig
{
    public string Host { get; init; } = "localhost";
    public int Port { get; init; } = 7720;

    /// <summary>Max outbound frame rate (matches Python server 90 Hz clock).</summary>
    public int MaxSendFps { get; init; } = 90;

    public static BrowSyncConfig Load()
    {
        foreach (var path in ConfigSearchPaths())
        {
            try
            {
                if (!File.Exists(path)) continue;
                using var stream = File.OpenRead(path);
                using var doc = JsonDocument.Parse(stream);
                if (!doc.RootElement.TryGetProperty("client", out var client)) continue;

                return new BrowSyncConfig
                {
                    Host = client.TryGetProperty("host", out var h) ? h.GetString() ?? "localhost" : "localhost",
                    Port = client.TryGetProperty("port", out var p) && p.TryGetInt32(out var port) ? port : 7720,
                    MaxSendFps = client.TryGetProperty("max_send_fps", out var fps) && fps.TryGetInt32(out var f)
                        ? Math.Clamp(f, 30, 120)
                        : 90,
                };
            }
            catch
            {
                // Fall through to next path / defaults
            }
        }

        return new BrowSyncConfig();
    }

    private static IEnumerable<string> ConfigSearchPaths()
    {
        var appData = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
        yield return Path.Combine(appData, "VRCFaceTracking", "config.json");
        yield return Path.Combine(appData, "BrowSync", "config.json");

        // Repo / working-directory config (useful during development)
        yield return Path.Combine(Directory.GetCurrentDirectory(), "config.json");
    }
}
