using Microsoft.Extensions.Logging;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading.Channels;

namespace BrowSyncModule;

// ---------------------------------------------------------------------------
// JSON contract — mirrors the Python server protocol exactly
// ---------------------------------------------------------------------------

internal sealed class BrowFrame
{
    [JsonPropertyName("type")]
    public string Type { get; set; } = "";

    [JsonPropertyName("ts")]
    public double Timestamp { get; set; }

    [JsonPropertyName("outputs")]
    public BrowOutputs? Outputs { get; set; }

    [JsonPropertyName("mode")]
    public string Mode { get; set; } = "unknown";
}

internal sealed class BrowOutputs
{
    [JsonPropertyName("BrowInnerUpLeft")]   public float BrowInnerUpLeft   { get; set; }
    [JsonPropertyName("BrowInnerUpRight")]  public float BrowInnerUpRight  { get; set; }
    [JsonPropertyName("BrowOuterUpLeft")]   public float BrowOuterUpLeft   { get; set; }
    [JsonPropertyName("BrowOuterUpRight")]  public float BrowOuterUpRight  { get; set; }
    [JsonPropertyName("BrowLowererLeft")]   public float BrowLowererLeft   { get; set; }
    [JsonPropertyName("BrowLowererRight")]  public float BrowLowererRight  { get; set; }
    [JsonPropertyName("BrowPinchLeft")]     public float BrowPinchLeft     { get; set; }
    [JsonPropertyName("BrowPinchRight")]    public float BrowPinchRight    { get; set; }
}

/// <summary>Outgoing frame carrying VRCFT eye/face inputs for server inference.</summary>
internal sealed class InputFrameMessage
{
    [JsonPropertyName("type")]
    public string Type { get; init; } = "frame";

    [JsonPropertyName("ts")]
    public double Timestamp { get; init; }

    [JsonPropertyName("inputs")]
    public Dictionary<string, float> Inputs { get; init; } = new();
}

internal sealed class PingMessage
{
    [JsonPropertyName("type")]
    public string Type { get; init; } = "ping";
}

// ---------------------------------------------------------------------------
// Connection state
// ---------------------------------------------------------------------------

internal enum WsConnectionState { Disconnected, Connecting, Connected }

// ---------------------------------------------------------------------------
// WebSocket client
// ---------------------------------------------------------------------------

/// <summary>
/// Maintains a persistent WebSocket connection to the BrowSync Python server.
///
/// Outgoing direction: caller enqueues input frames via <see cref="TryEnqueueFrame"/>.
///   The internal send loop drains the queue and writes to the socket.
///   Only the latest frame is kept (capacity-1, DropOldest) so stale data
///   never accumulates across a reconnect cycle.
///
/// Incoming direction: the receive loop parses server messages and exposes the
///   latest brow outputs via <see cref="LatestOutputs"/> and <see cref="LastMode"/>.
///
/// All WebSocket writes are serialised through <see cref="_wsSendLock"/> —
/// concurrent SendAsync on ClientWebSocket is illegal and would throw.
/// </summary>
internal sealed class BrowSyncClient : IDisposable
{
    // -- Config --------------------------------------------------------------
    private readonly Uri      _serverUri;
    private readonly TimeSpan _reconnectDelay   = TimeSpan.FromSeconds(3);
    private readonly TimeSpan _pingInterval     = TimeSpan.FromSeconds(5);
    private readonly int      _receiveBufferSize = 8192;

    // -- State ---------------------------------------------------------------
    private volatile BrowOutputs?       _latestOutputs;
    private volatile WsConnectionState  _state    = WsConnectionState.Disconnected;
    private volatile string             _lastMode = "disconnected";
    private long _framesReceived;

    private CancellationTokenSource? _cts;
    private Thread?                  _thread;

    // Outgoing frame queue: capacity 1, DropOldest so only the freshest frame
    // is ever in flight. TryWrite is lock-free and non-blocking.
    private readonly Channel<string> _outChannel = Channel.CreateBounded<string>(
        new BoundedChannelOptions(1) { FullMode = BoundedChannelFullMode.DropOldest }
    );

    // Serialises all WebSocket SendAsync calls — concurrent sends are invalid.
    private readonly SemaphoreSlim _wsSendLock = new(1, 1);

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true,
    };

    // -- Public interface ----------------------------------------------------

    public BrowOutputs?      LatestOutputs => _latestOutputs;
    public WsConnectionState State         => _state;
    public string            LastMode      => _lastMode;
    public long              FramesReceived => Interlocked.Read(ref _framesReceived);

    public BrowSyncClient(string host = "localhost", int port = 7720)
    {
        _serverUri = new Uri($"ws://{host}:{port}");
    }

    /// <summary>
    /// Enqueues a JSON frame string for sending on the next send-loop tick.
    /// Non-blocking; drops the oldest queued frame if the slot is already taken.
    /// Returns false when the channel is completed (after Dispose).
    /// </summary>
    public bool TryEnqueueFrame(string json) => _outChannel.Writer.TryWrite(json);

    public void Start()
    {
        _cts    = new CancellationTokenSource();
        _thread = new Thread(RunLoop)
        {
            Name         = "BrowSync-WS",
            IsBackground = true,
        };
        _thread.Start();
    }

    public void Stop()
    {
        _cts?.Cancel();
        _thread?.Join(TimeSpan.FromSeconds(5));
        _cts?.Dispose();
        _cts = null;
    }

    public void Dispose()
    {
        Stop();
        _outChannel.Writer.TryComplete();
        _wsSendLock.Dispose();
    }

    // -- Background loop -----------------------------------------------------

    private void RunLoop()
    {
        var token = _cts!.Token;

        while (!token.IsCancellationRequested)
        {
            try
            {
                ConnectAndReceive(token).GetAwaiter().GetResult();
            }
            catch (OperationCanceledException)
            {
                break;
            }
            catch (Exception ex)
            {
                BrowSyncModule.Log?.LogWarning(
                    $"[BrowSync] WS error: {ex.Message}. Reconnecting in {_reconnectDelay.TotalSeconds}s...");
            }

            _state         = WsConnectionState.Disconnected;
            _latestOutputs = null;

            if (!token.IsCancellationRequested)
                Thread.Sleep(_reconnectDelay);
        }

        _state = WsConnectionState.Disconnected;
    }

    private async Task ConnectAndReceive(CancellationToken token)
    {
        _state = WsConnectionState.Connecting;
        BrowSyncModule.Log?.LogInformation($"[BrowSync] Connecting to {_serverUri}...");

        using var ws = new ClientWebSocket();
        ws.Options.KeepAliveInterval = TimeSpan.FromSeconds(10);

        await ws.ConnectAsync(_serverUri, token);
        _state = WsConnectionState.Connected;
        BrowSyncModule.Log?.LogInformation("[BrowSync] Connected to BrowSync server.");

        // Recalibrate all subsystems on (re)connect so state is clean
        await SendJsonAsync(ws, """{"type":"recalibrate","target":"all"}""", token);

        // Use a linked CTS so we can cancel the remaining tasks promptly
        // once any one of them finishes (e.g. WS closes, ping timer fires after disconnect).
        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(token);

        using var pingTimer = new PeriodicTimer(_pingInterval);

        var pingTask = PingLoop(ws, pingTimer, linkedCts.Token);
        var recvTask = ReceiveLoop(ws, linkedCts.Token);
        var sendTask = SendLoop(ws, linkedCts.Token);

        // When any loop finishes, cancel the others promptly
        await Task.WhenAny(pingTask, recvTask, sendTask);
        linkedCts.Cancel();

        // Close the WebSocket cleanly if still open
        if (ws.State == WebSocketState.Open)
        {
            try { await ws.CloseAsync(WebSocketCloseStatus.NormalClosure, "done", CancellationToken.None); }
            catch { /* ignore close errors */ }
        }

        await Task.WhenAll(pingTask, recvTask, sendTask);
    }

    // -- Loops ---------------------------------------------------------------

    private async Task ReceiveLoop(ClientWebSocket ws, CancellationToken token)
    {
        var buffer = new byte[_receiveBufferSize];
        var sb     = new StringBuilder();

        while (ws.State == WebSocketState.Open && !token.IsCancellationRequested)
        {
            sb.Clear();
            WebSocketReceiveResult result;

            do
            {
                result = await ws.ReceiveAsync(buffer, token);

                if (result.MessageType == WebSocketMessageType.Close)
                    return;

                sb.Append(Encoding.UTF8.GetString(buffer, 0, result.Count));
            }
            while (!result.EndOfMessage);

            ProcessMessage(sb.ToString());
        }
    }

    private async Task PingLoop(ClientWebSocket ws, PeriodicTimer timer, CancellationToken token)
    {
        var pingJson = JsonSerializer.Serialize(new PingMessage());
        try
        {
            while (await timer.WaitForNextTickAsync(token))
            {
                if (ws.State != WebSocketState.Open) break;
                await SendJsonAsync(ws, pingJson, token);
            }
        }
        catch (OperationCanceledException) { }
    }

    /// <summary>
    /// Drains <see cref="_outChannel"/> and writes each frame to the WebSocket.
    /// Polls every 2ms when the queue is empty to stay responsive without busy-waiting.
    /// Exits cleanly on cancellation or socket close.
    /// </summary>
    private async Task SendLoop(ClientWebSocket ws, CancellationToken token)
    {
        while (!token.IsCancellationRequested && ws.State == WebSocketState.Open)
        {
            if (_outChannel.Reader.TryRead(out var msg))
            {
                await SendJsonAsync(ws, msg, token);
            }
            else
            {
                try   { await Task.Delay(2, token); }
                catch (OperationCanceledException) { break; }
            }
        }
    }

    // -- Send helper ---------------------------------------------------------

    private async Task SendJsonAsync(ClientWebSocket ws, string json, CancellationToken token)
    {
        await _wsSendLock.WaitAsync(token);
        try
        {
            var bytes = Encoding.UTF8.GetBytes(json);
            await ws.SendAsync(bytes, WebSocketMessageType.Text, endOfMessage: true, token);
        }
        finally
        {
            _wsSendLock.Release();
        }
    }

    // -- Message processing --------------------------------------------------

    private void ProcessMessage(string json)
    {
        try
        {
            var frame = JsonSerializer.Deserialize<BrowFrame>(json, JsonOpts);
            if (frame is null) return;

            if (frame.Type == "brow" && frame.Outputs is not null)
            {
                _latestOutputs = frame.Outputs;
                _lastMode      = frame.Mode;
                Interlocked.Increment(ref _framesReceived);
            }
            // pong / reset_ack / recalibrate_ack / mode_ack / calibration messages
            // are intentionally ignored here — add handlers as needed.
        }
        catch (JsonException)
        {
            // Malformed message — skip silently
        }
    }
}
