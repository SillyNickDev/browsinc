namespace BrowSyncModule;

/// <summary>
/// Derives a blink-event signal from raw lid openness.
///
/// The schema defines BlinkLeft/BlinkRight as a blink EVENT: ~0 while the eye
/// is open, rising toward 1 during the ~120ms closure. The synthetic training
/// data generates it that way.
///
/// This module used to send <c>1 - Openness</c> instead, which is a different
/// quantity: a user whose resting openness is 0.65 was reporting a constant
/// blink of 0.35. The rule estimator multiplies that by
/// <c>blink_suppress_raise = 0.30</c>, so the live brow raise was being
/// permanently damped by roughly 0.1 in a way the model never saw during
/// training — and the amount varied per user with their headset fit.
///
/// Openness is normalised against a slowly-adapting estimate of this user's
/// fully-open lid position, so the output is ~0 at rest regardless of fit and
/// reaches 1 on a full closure.
/// </summary>
internal sealed class BlinkDetector
{
    // The baseline must climb quickly enough to settle within a few seconds of
    // startup, but fall slowly enough that a blink (or a long squint) does not
    // drag it down and make subsequent blinks register as shallower.
    private const float RisePerSecond = 3.0f;
    private const float FallPerSecond = 0.05f;

    // Guards against a divide-by-near-zero if the tracker reports a closed eye
    // for a long time, and against treating a half-lidded user as fully open.
    private const float MinBaseline = 0.25f;

    private float _baseline = 0.65f;
    private bool _seeded;

    public float Baseline => _baseline;

    public float Update(float openness, float dtSeconds)
    {
        openness = Math.Clamp(openness, 0f, 1f);

        if (!_seeded)
        {
            _baseline = Math.Max(openness, MinBaseline);
            _seeded = true;
        }

        var rate = openness > _baseline ? RisePerSecond : FallPerSecond;
        var alpha = 1f - MathF.Exp(-rate * MathF.Max(dtSeconds, 0f));
        _baseline += (openness - _baseline) * alpha;

        if (_baseline < MinBaseline)
            _baseline = MinBaseline;

        return Math.Clamp(1f - (openness / _baseline), 0f, 1f);
    }

    public void Reset()
    {
        _baseline = 0.65f;
        _seeded = false;
    }
}
