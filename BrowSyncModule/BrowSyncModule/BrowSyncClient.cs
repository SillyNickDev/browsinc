using System.Buffers;
using System.Net.WebSockets;
using System.Text.Json;
using System.Threading.Channels;
using Microsoft.Extensions.Logging;

namespace BrowSyncModule;

internal enum WsConnectionState { Disconnected, Connecting, Connected }

// ---------------------------------------------------------------------------
// Outbound message envelope (pooled byte buffer + valid length)
// ---------------------------------------------------------------------------

internal readonly struct OutboundMessage
{
    public readonly byte[] Buffer;
    public readonly int Length;
    public readonly bool Pooled;

    public OutboundMessage(byte[] buffer, int length, bool pooled)
    {
        Buffer = buffer;
        Length = length;
        Pooled = pooled;
    }

    public ReadOnlyMemory<byte> Memory => Buffer.AsMemory(0, Length);

    public void Release()
    {
        if (Pooled)
            ArrayPool<byte>.Shared.Return(Buffer);
    }
}

// ---------------------------------------------------------------------------
// WebSocket client
// ---------------------------------------------------------------------------

/// <summary>
/// Persistent WebSocket link to the BrowSync Python inference server.
/// All socket I/O runs on a single background thread; VRCFT's Update thread
/// only enqueues frames and reads the latest output snapshot.
/// </summary>
internal sealed class BrowSyncClient : IDisposable
{
    private readonly Uri _serverUri;
    private readonly TimeSpan _pingInterval = TimeSpan.FromSeconds(5);
    private readonly TimeSpan _statusInterval = TimeSpan.FromSeconds(10);
    private readonly int _maxSendIntervalMs;
    private readonly int _receiveBufferSize = 8192;

    // Reconnect backoff. A fixed 3s retry hammers the socket for as long as the
    // server is down, which in practice is "until the user notices"; backing off
    // to 15s keeps the log readable and the retry cost negligible.
    private static readonly TimeSpan ReconnectDelayMin = TimeSpan.FromSeconds(1);
    private static readonly TimeSpan ReconnectDelayMax = TimeSpan.FromSeconds(15);
    private TimeSpan _reconnectDelay = ReconnectDelayMin;

    /// <summary>
    /// How long a brow message stays valid. The server runs a 90Hz clock, so
    /// 400ms without one means it has stopped producing output even if the
    /// socket is still open. Mirrors the server's own 0.5s VRCFT input expiry.
    /// </summary>
    private const long OutputStaleMs = 400;

    private readonly object _outputLock = new();
    private BrowOutputValues _latestOutputs;
    private bool _hasOutputs;
    private long _lastOutputTick;
    private string _lastMode = "disconnected";

    private readonly ServerStatus _status = new();
    private readonly object _statusLock = new();

    private volatile WsConnectionState _state = WsConnectionState.Disconnected;
    private long _framesReceived;

    private CancellationTokenSource? _cts;
    private Thread? _thread;

    private readonly Channel<OutboundMessage> _outChannel = Channel.CreateBounded<OutboundMessage>(
        new BoundedChannelOptions(1) { FullMode = BoundedChannelFullMode.DropOldest });

    private readonly SemaphoreSlim _wsSendLock = new(1, 1);

    private long _lastSendTick;

    public WsConnectionState State => _state;
    public string LastMode => _lastMode;
    public long FramesReceived => Interlocked.Read(ref _framesReceived);
    public ServerStatus Status
    {
        get
        {
            lock (_statusLock)
            {
                return new ServerStatus
                {
                    Mode = _status.Mode,
                    HeadTracking = _status.HeadTracking,
                    MicActive = _status.MicActive,
                    ModelLoaded = _status.ModelLoaded,
                    CalibrationPhase = _status.CalibrationPhase,
                    HeadCalibrated = _status.HeadCalibrated,
                    FramesReceived = FramesReceived,
                };
            }
        }
    }

    public BrowSyncClient(string host, int port, int maxSendFps = 90)
    {
        _serverUri = new Uri($"ws://{host}:{port}");
        _maxSendIntervalMs = Math.Max(1, 1000 / Math.Clamp(maxSendFps, 30, 120));
    }

    /// <summary>
    /// Enqueue a tracker frame if connected and send-rate limit allows.
    /// Drops the oldest queued frame when the socket is busy (capacity 1).
    /// </summary>
    public void TryEnqueueFrame(TrackerInputs inputs, long timestampMs)
    {
        if (_state != WsConnectionState.Connected) return;

        var now = Environment.TickCount64;
        if (now - _lastSendTick < _maxSendIntervalMs) return;
        _lastSendTick = now;

        try
        {
            var (buffer, length) = InputFrameBuilder.BuildFrameJson(timestampMs, inputs);
            EnqueueMessage(new OutboundMessage(buffer, length, pooled: true));
        }
        catch (Exception ex)
        {
            BrowSyncModule.Log?.LogDebug($"[BrowSync] Frame enqueue error: {ex.Message}");
        }
    }

    /// <summary>
    /// Read the latest brow outputs and mode into caller-owned locals (thread-safe).
    /// Returns false when no output has arrived yet, or when the most recent one
    /// is older than <see cref="OutputStaleMs"/> — the caller must then fade the
    /// brows out rather than keep applying a frozen value.
    /// </summary>
    public bool TryGetOutputSnapshot(out BrowOutputValues outputs, out string mode)
    {
        lock (_outputLock)
        {
            var fresh = _hasOutputs
                && Environment.TickCount64 - _lastOutputTick <= OutputStaleMs;

            mode = fresh ? _lastMode : "stale";
            outputs = fresh ? _latestOutputs : BrowOutputValues.Zero;
            return fresh;
        }
    }

    public void Start()
    {
        _cts = new CancellationTokenSource();
        _thread = new Thread(RunLoop)
        {
            Name = "BrowSync-WS",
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

    private void EnqueueMessage(OutboundMessage msg)
    {
        // Release any stale queued frame before replacing (avoids pool leaks with DropOldest)
        while (_outChannel.Reader.TryRead(out var stale))
            stale.Release();

        if (!_outChannel.Writer.TryWrite(msg))
            msg.Release();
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
                // A clean return means the link was up and then closed, so the
                // next attempt should retry promptly rather than inherit the
                // backoff accumulated by earlier failures.
                _reconnectDelay = ReconnectDelayMin;
            }
            catch (OperationCanceledException)
            {
                break;
            }
            catch (Exception ex)
            {
                BrowSyncModule.Log?.LogWarning(
                    $"[BrowSync] WS error: {ex.Message}. Reconnecting in {_reconnectDelay.TotalSeconds:0.#}s...");
            }

            ClearOutputs();
            _state = WsConnectionState.Disconnected;

            if (!token.IsCancellationRequested)
            {
                token.WaitHandle.WaitOne(_reconnectDelay);

                var next = _reconnectDelay.TotalSeconds * 2;
                _reconnectDelay = TimeSpan.FromSeconds(Math.Min(next, ReconnectDelayMax.TotalSeconds));
            }
        }

        _state = WsConnectionState.Disconnected;
    }

    private void ClearOutputs()
    {
        lock (_outputLock)
        {
            _hasOutputs = false;
            _latestOutputs = BrowOutputValues.Zero;
            _lastOutputTick = 0;
            _lastMode = "disconnected";
        }

        lock (_statusLock)
        {
            _status.Mode = "disconnected";
            _status.HeadTracking = false;
            _status.MicActive = false;
            _status.ModelLoaded = false;
            _status.CalibrationPhase = "unknown";
            _status.HeadCalibrated = false;
        }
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

        await SendStaticAsync(ws, InputFrameBuilder.RecalibrateAllJson, token);
        await SendStaticAsync(ws, InputFrameBuilder.GetStatusJson, token);
        await SendStaticAsync(ws, InputFrameBuilder.GetCalibrationJson, token);

        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(token);
        using var pingTimer = new PeriodicTimer(_pingInterval);
        using var statusTimer = new PeriodicTimer(_statusInterval);

        var pingTask = PingLoop(ws, pingTimer, linkedCts.Token);
        var statusTask = StatusPollLoop(ws, statusTimer, linkedCts.Token);
        var recvTask = ReceiveLoop(ws, linkedCts.Token);
        var sendTask = SendLoop(ws, linkedCts.Token);

        await Task.WhenAny(pingTask, statusTask, recvTask, sendTask);
        linkedCts.Cancel();

        if (ws.State == WebSocketState.Open)
        {
            try { await ws.CloseAsync(WebSocketCloseStatus.NormalClosure, "done", CancellationToken.None); }
            catch { /* ignore */ }
        }

        await Task.WhenAll(pingTask, statusTask, recvTask, sendTask);
    }

    // -- Loops ---------------------------------------------------------------

    private async Task ReceiveLoop(ClientWebSocket ws, CancellationToken token)
    {
        var buffer = ArrayPool<byte>.Shared.Rent(_receiveBufferSize);

        // Messages arrive at the server's 90Hz output rate. Accumulating them as
        // UTF-8 bytes and handing the raw memory to JsonDocument avoids the two
        // string allocations per message the StringBuilder path required
        // (Encoding.UTF8.GetString per fragment, then StringBuilder.ToString),
        // plus the transcode work — System.Text.Json parses UTF-8 natively.
        var accumulator = new ArrayBufferWriter<byte>(_receiveBufferSize);

        try
        {
            while (ws.State == WebSocketState.Open && !token.IsCancellationRequested)
            {
                accumulator.Clear();
                WebSocketReceiveResult result;

                do
                {
                    result = await ws.ReceiveAsync(new ArraySegment<byte>(buffer), token);

                    if (result.MessageType == WebSocketMessageType.Close)
                        return;

                    accumulator.Write(buffer.AsSpan(0, result.Count));
                }
                while (!result.EndOfMessage);

                ProcessMessage(accumulator.WrittenMemory);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private async Task PingLoop(ClientWebSocket ws, PeriodicTimer timer, CancellationToken token)
    {
        try
        {
            while (await timer.WaitForNextTickAsync(token))
            {
                if (ws.State != WebSocketState.Open) break;
                await SendStaticAsync(ws, InputFrameBuilder.PingJson, token);
            }
        }
        catch (OperationCanceledException) { }
    }

    private async Task StatusPollLoop(ClientWebSocket ws, PeriodicTimer timer, CancellationToken token)
    {
        try
        {
            while (await timer.WaitForNextTickAsync(token))
            {
                if (ws.State != WebSocketState.Open) break;
                await SendStaticAsync(ws, InputFrameBuilder.GetStatusJson, token);
                await SendStaticAsync(ws, InputFrameBuilder.GetCalibrationJson, token);
            }
        }
        catch (OperationCanceledException) { }
    }

    private async Task SendLoop(ClientWebSocket ws, CancellationToken token)
    {
        try
        {
            while (await _outChannel.Reader.WaitToReadAsync(token))
            {
                while (_outChannel.Reader.TryRead(out var msg))
                {
                    if (ws.State != WebSocketState.Open) break;
                    try
                    {
                        await SendBytesAsync(ws, msg.Memory, token);
                    }
                    finally
                    {
                        msg.Release();
                    }
                }
            }
        }
        catch (OperationCanceledException) { }
    }

    // -- Send helpers --------------------------------------------------------

    private async Task SendStaticAsync(ClientWebSocket ws, ReadOnlyMemory<byte> bytes, CancellationToken token)
    {
        await SendBytesAsync(ws, bytes, token);
    }

    private async Task SendBytesAsync(ClientWebSocket ws, ReadOnlyMemory<byte> bytes, CancellationToken token)
    {
        await _wsSendLock.WaitAsync(token);
        try
        {
            await ws.SendAsync(bytes, WebSocketMessageType.Text, endOfMessage: true, token);
        }
        finally
        {
            _wsSendLock.Release();
        }
    }

    // -- Message processing --------------------------------------------------

    private void ProcessMessage(ReadOnlyMemory<byte> utf8Json)
    {
        try
        {
            using var doc = JsonDocument.Parse(utf8Json);
            var root = doc.RootElement;
            if (!root.TryGetProperty("type", out var typeEl)) return;

            var type = typeEl.GetString();
            switch (type)
            {
                case "brow":
                    ProcessBrowMessage(root);
                    break;
                case "status":
                    ProcessStatusMessage(root);
                    break;
                case "calibration":
                    ProcessCalibrationMessage(root);
                    break;
            }
        }
        catch (JsonException)
        {
            // Malformed — skip
        }
    }

    private void ProcessBrowMessage(JsonElement root)
    {
        if (!root.TryGetProperty("outputs", out var outputsEl)) return;

        var values = new BrowOutputValues(
            GetFloat(outputsEl, "BrowInnerUpLeft"),
            GetFloat(outputsEl, "BrowInnerUpRight"),
            GetFloat(outputsEl, "BrowOuterUpLeft"),
            GetFloat(outputsEl, "BrowOuterUpRight"),
            GetFloat(outputsEl, "BrowLowererLeft"),
            GetFloat(outputsEl, "BrowLowererRight"),
            GetFloat(outputsEl, "BrowPinchLeft"),
            GetFloat(outputsEl, "BrowPinchRight"));

        var mode = root.TryGetProperty("mode", out var modeEl)
            ? modeEl.GetString() ?? "unknown"
            : "unknown";

        lock (_outputLock)
        {
            _latestOutputs = values;
            _hasOutputs = true;
            _lastOutputTick = Environment.TickCount64;
            _lastMode = mode;
        }

        lock (_statusLock)
        {
            _status.Mode = mode;
            if (root.TryGetProperty("head_tracking", out var ht))
                _status.HeadTracking = ht.GetBoolean();
            if (root.TryGetProperty("mic_active", out var mic))
                _status.MicActive = mic.GetBoolean();
        }

        Interlocked.Increment(ref _framesReceived);
    }

    private void ProcessStatusMessage(JsonElement root)
    {
        lock (_statusLock)
        {
            if (root.TryGetProperty("mode", out var mode))
                _status.Mode = mode.GetString() ?? _status.Mode;
            if (root.TryGetProperty("head_tracking", out var ht))
                _status.HeadTracking = ht.GetBoolean();
            if (root.TryGetProperty("mic_active", out var mic))
                _status.MicActive = mic.GetBoolean();
            if (root.TryGetProperty("model_loaded", out var ml))
                _status.ModelLoaded = ml.GetBoolean();
        }
    }

    private void ProcessCalibrationMessage(JsonElement root)
    {
        lock (_statusLock)
        {
            if (root.TryGetProperty("phase", out var phase))
                _status.CalibrationPhase = phase.GetString() ?? _status.CalibrationPhase;
            if (root.TryGetProperty("head_calibrated", out var hc))
                _status.HeadCalibrated = hc.GetBoolean();
        }
    }

    private static float GetFloat(JsonElement el, string name)
    {
        if (!el.TryGetProperty(name, out var prop)) return 0f;
        return prop.TryGetSingle(out var f) ? f : (float)prop.GetDouble();
    }
}
