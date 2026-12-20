//! Smooth scrolling physics for pointer scroll inputs.
//!
//! Discrete inputs such as mouse wheel notches are smoothed with an adaptive
//! cubic-bezier curve. Continuous inputs such as touchpad pans are applied as
//! they arrive, and the velocity of a released pan carries on as a friction
//! glide. Built-in scrollable elements use this module automatically when
//! reduced motion is not enabled. Custom scroll containers can use it
//! directly:
//!
//! - [`SmoothScrollState`] tracks the running motion and clamps it to the
//!   container's scrollable range. Feed it wheel deltas with
//!   [`SmoothScrollState::update`], touchpad deltas with
//!   [`SmoothScrollState::update_pan`], and schedule frames with
//!   [`drive_smooth_scroll`].
//! - [`SmoothScrollPhysics`] is the underlying adaptive curve, for containers
//!   that schedule frames themselves or customize [`SmoothScrollSettings`].
//!
//! Scroll offsets use GPUI's convention: the origin is `(0, 0)`, and scrolling
//! content down or right produces negative offsets bounded by `-max_offset`.

use std::{cell::RefCell, collections::VecDeque, rc::Rc, time::Duration};

use gpui_scheduler::Instant;

use crate::{App, EntityId, Pixels, Point, TouchPhase, Window, point, px};

const MIN_DURATION: Duration = Duration::from_millis(50);
const MAX_DURATION: Duration = Duration::from_millis(200);

const INTERVAL_RATIO: f64 = 2.0;

const CURRENT_VELOCITY_WEIGHTING: f64 = 0.25;

const STOP_DECELERATION_WEIGHTING: f64 = 0.4;

/// Fraction of a glide's velocity shed per millisecond of friction. At this
/// rate a glide keeps roughly a tenth of its speed after a second.
const GLIDE_FRICTION_PER_MS: f64 = 0.004;

/// A glide ends once its speed drops below this many pixels per second.
const GLIDE_STOP_SPEED: f32 = 10.0;

/// A pan released slower than this many pixels per second does not glide.
const GLIDE_MIN_SPEED: f32 = 500.0;

/// A pan stream that stays quiet for this long is treated as released, for
/// platforms that do not report the end of a touchpad gesture.
const PAN_RELEASE_DELAY: Duration = Duration::from_millis(50);

/// Only velocities sampled this recently are averaged into the release
/// velocity.
const PAN_VELOCITY_RELEVANCE: Duration = Duration::from_millis(100);

/// Samples closer together than this produce a volatile velocity, so they are
/// folded into the next sample.
const PAN_MIN_SAMPLE_INTERVAL: Duration = Duration::from_millis(5);

/// Upper bound on the velocities retained for the release estimate.
const PAN_VELOCITY_QUEUE_SIZE: usize = 5;

/// Tunables for [`SmoothScrollPhysics`].
#[derive(Clone, Copy, Debug)]
pub struct SmoothScrollSettings {
    /// Minimum animation duration per event.
    pub min_duration: Duration,
    /// Maximum animation duration per event.
    pub max_duration: Duration,
    /// How much longer the animation is than the average recent event
    /// interval.
    pub interval_ratio: f64,
    /// How strongly the current velocity shapes the timing function.
    pub current_velocity_weighting: f64,
    /// How strongly the animation decelerates at its end.
    pub stop_deceleration_weighting: f64,
}

impl Default for SmoothScrollSettings {
    fn default() -> Self {
        Self {
            min_duration: MIN_DURATION,
            max_duration: MAX_DURATION,
            interval_ratio: INTERVAL_RATIO,
            current_velocity_weighting: CURRENT_VELOCITY_WEIGHTING,
            stop_deceleration_weighting: STOP_DECELERATION_WEIGHTING,
        }
    }
}

/// A cubic bezier timing function
#[derive(Clone, Copy, Debug)]
struct KeySpline {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    samples: [f64; SAMPLE_COUNT],
}

const SAMPLE_COUNT: usize = 11;
const SAMPLE_STEP: f64 = 1.0 / (SAMPLE_COUNT - 1) as f64;
const NEWTON_ITERATIONS: usize = 4;
const NEWTON_MIN_SLOPE: f64 = 0.02;
const SUBDIVISION_PRECISION: f64 = 0.0000001;
const SUBDIVISION_MAX_ITERATIONS: usize = 10;

impl KeySpline {
    fn new(x1: f64, y1: f64, x2: f64, y2: f64) -> Self {
        let mut spline = Self {
            x1,
            y1,
            x2,
            y2,
            samples: [0.0; SAMPLE_COUNT],
        };
        if x1 != y1 || x2 != y2 {
            for (i, sample) in spline.samples.iter_mut().enumerate() {
                *sample = calc_bezier(i as f64 * SAMPLE_STEP, x1, x2);
            }
        }
        spline
    }

    fn value(&self, x: f64) -> f64 {
        if self.x1 == self.y1 && self.x2 == self.y2 {
            return x;
        }
        calc_bezier(self.t_for_x(x), self.y1, self.y2)
    }

    /// Returns `(dx/dt, dy/dt)` at the given x.
    fn derivative(&self, x: f64) -> (f64, f64) {
        let t = self.t_for_x(x);
        (
            get_slope(t, self.x1, self.x2),
            get_slope(t, self.y1, self.y2),
        )
    }

    fn t_for_x(&self, x: f64) -> f64 {
        // Early return when x == 1.0 to avoid floating-point inaccuracies.
        if x == 1.0 {
            return 1.0;
        }

        // Find the interval where t lies.
        let mut interval_start = 0.0;
        let mut current_sample = 1;
        while current_sample != SAMPLE_COUNT - 1 && self.samples[current_sample] <= x {
            interval_start += SAMPLE_STEP;
            current_sample += 1;
        }
        current_sample -= 1;

        // Interpolate to provide an initial guess for t.
        let dist = (x - self.samples[current_sample])
            / (self.samples[current_sample + 1] - self.samples[current_sample]);
        let guess_for_t = interval_start + dist * SAMPLE_STEP;

        // If the slope is too small, Newton-Raphson will not converge on a
        // root, so fall back to bisection.
        let initial_slope = get_slope(guess_for_t, self.x1, self.x2);
        if initial_slope >= NEWTON_MIN_SLOPE {
            self.newton_raphson_iterate(x, guess_for_t)
        } else if initial_slope == 0.0 {
            guess_for_t
        } else {
            self.binary_subdivide(x, interval_start, interval_start + SAMPLE_STEP)
        }
    }

    fn newton_raphson_iterate(&self, x: f64, mut guess_t: f64) -> f64 {
        for _ in 0..NEWTON_ITERATIONS {
            let current_x = calc_bezier(guess_t, self.x1, self.x2) - x;
            let current_slope = get_slope(guess_t, self.x1, self.x2);
            if current_slope == 0.0 {
                return guess_t;
            }
            guess_t -= current_x / current_slope;
        }
        guess_t
    }

    fn binary_subdivide(&self, x: f64, mut a: f64, mut b: f64) -> f64 {
        let mut current_t;
        let mut current_x;
        let mut i = 0;
        loop {
            current_t = a + (b - a) / 2.0;
            current_x = calc_bezier(current_t, self.x1, self.x2) - x;
            if current_x > 0.0 {
                b = current_t;
            } else {
                a = current_t;
            }
            i += 1;
            if current_x.abs() <= SUBDIVISION_PRECISION || i >= SUBDIVISION_MAX_ITERATIONS {
                break;
            }
        }
        current_t
    }
}

fn a(a1: f64, a2: f64) -> f64 {
    1.0 - 3.0 * a2 + 3.0 * a1
}

fn b(a1: f64, a2: f64) -> f64 {
    3.0 * a2 - 6.0 * a1
}

fn c(a1: f64) -> f64 {
    3.0 * a1
}

/// Evaluates the cubic bezier polynomial with Horner's scheme.
fn calc_bezier(t: f64, a1: f64, a2: f64) -> f64 {
    ((a(a1, a2) * t + b(a1, a2)) * t + c(a1)) * t
}

fn get_slope(t: f64, a1: f64, a2: f64) -> f64 {
    3.0 * a(a1, a2) * t * t + 2.0 * b(a1, a2) * t + c(a1)
}

/// An adaptive cubic-bezier animation that preserves velocity across retargeting.
///
/// `SmoothScrollPhysics` computes positions and velocities for a scroll offset
/// over time. Most applications should use [`SmoothScrollState`] instead, which
/// manages retargeting and clamping against a scrollable range.
#[derive(Debug)]
pub struct SmoothScrollPhysics {
    settings: SmoothScrollSettings,
    /// The previous three event timestamps, used to average intervals.
    previous_event_times: [Instant; 3],
    start_time: Instant,
    start_position: Point<Pixels>,
    destination: Point<Pixels>,
    duration: Duration,
    timing_function_x: KeySpline,
    timing_function_y: KeySpline,
    is_first_iteration: bool,
}

impl SmoothScrollPhysics {
    /// Creates a new animation starting at `start_position` at `now`.
    ///
    /// Call [`Self::update`] to set the initial destination before sampling
    /// positions or velocities.
    pub fn new(
        now: Instant,
        start_position: Point<Pixels>,
        settings: SmoothScrollSettings,
    ) -> Self {
        Self {
            settings,
            previous_event_times: [now; 3],
            start_time: now,
            start_position,
            destination: start_position,
            duration: Duration::ZERO,
            timing_function_x: KeySpline::new(0.0, 0.0, 1.0, 1.0),
            timing_function_y: KeySpline::new(0.0, 0.0, 1.0, 1.0),
            is_first_iteration: true,
        }
    }

    /// Retargets the animation to `destination`, preserving the position and
    /// velocity it has at `now`.
    pub fn update(&mut self, now: Instant, destination: Point<Pixels>) {
        self.update_with_velocity(now, destination, Point::default());
    }

    /// Like [`Self::update`], but a fresh animation starts from
    /// `current_velocity` (pixels per second) instead of at rest.
    fn update_with_velocity(
        &mut self,
        now: Instant,
        destination: Point<Pixels>,
        mut current_velocity: Point<Pixels>,
    ) {
        if self.is_first_iteration {
            self.initialize_history(now);
        }

        let duration = self.compute_duration(now);

        if !self.is_first_iteration {
            // If an additional event has not changed the destination, do not
            // let another minimum duration reset slow things down. If it would,
            // continue with the existing timing function instead.
            if destination == self.destination && now + duration > self.start_time + self.duration {
                return;
            }

            current_velocity = self.velocity_at(now);
            self.start_position = self.position_at(now);
        }

        self.start_time = now;
        self.duration = duration;
        self.destination = destination;
        self.timing_function_x =
            self.timing_function(self.start_position.x, current_velocity.x, destination.x);
        self.timing_function_y =
            self.timing_function(self.start_position.y, current_velocity.y, destination.y);
        self.is_first_iteration = false;
    }

    /// Returns the current destination of the animation.
    pub fn destination(&self) -> Point<Pixels> {
        self.destination
    }

    /// Returns whether the animation has reached its destination at `now`.
    pub fn is_finished(&self, now: Instant) -> bool {
        self.duration.is_zero() || now > self.start_time + self.duration
    }

    /// Returns the animated position at `now`.
    pub fn position_at(&self, now: Instant) -> Point<Pixels> {
        if self.is_finished(now) {
            return self.destination;
        }

        let progress = self.progress_at(now);
        let progress_x = self.timing_function_x.value(progress);
        let progress_y = self.timing_function_y.value(progress);
        point(
            lerp(self.start_position.x, self.destination.x, progress_x),
            lerp(self.start_position.y, self.destination.y, progress_y),
        )
    }

    /// Returns the animated velocity in pixels per second at `now`.
    pub fn velocity_at(&self, now: Instant) -> Point<Pixels> {
        if self.is_finished(now) {
            return Point::default();
        }

        let progress = self.progress_at(now);
        point(
            self.velocity_component(
                progress,
                &self.timing_function_x,
                self.start_position.x,
                self.destination.x,
            ),
            self.velocity_component(
                progress,
                &self.timing_function_y,
                self.start_position.y,
                self.destination.y,
            ),
        )
    }

    fn velocity_component(
        &self,
        time_progress: f64,
        timing_function: &KeySpline,
        start: Pixels,
        destination: Pixels,
    ) -> Pixels {
        let (dt, dxy) = timing_function.derivative(time_progress);
        if dt == 0.0 {
            return if dxy >= 0.0 { Pixels::MAX } else { Pixels::MIN };
        }

        let slope = dxy / dt;
        let seconds = self.duration.as_secs_f64();
        Pixels::from((slope * distance(start, destination) / seconds) as f32)
    }

    fn progress_at(&self, now: Instant) -> f64 {
        if self.duration.is_zero() {
            return 1.0;
        }
        ((now - self.start_time).as_secs_f64() / self.duration.as_secs_f64()).clamp(0.0, 1.0)
    }

    /// Computes the animation duration from the recent event rate.
    fn compute_duration(&mut self, now: Instant) -> Duration {
        // Average the last 3 event intervals. Rounding errors of up to 2ms are
        // negligible here.
        let events_delta_ms = ((now - self.previous_event_times[2]).as_millis() / 3) as i64;
        self.previous_event_times[2] = self.previous_event_times[1];
        self.previous_event_times[1] = self.previous_event_times[0];
        self.previous_event_times[0] = now;

        // Quicker events produce shorter durations: scroll slowly and the
        // animation is longer and easier to follow, scroll quickly and it is
        // snappier. Averaging the three most recent intervals smooths out
        // fluctuations.
        let duration_ms = (events_delta_ms as f64 * self.settings.interval_ratio).clamp(
            self.settings.min_duration.as_secs_f64() * 1000.0,
            self.settings.max_duration.as_secs_f64() * 1000.0,
        );
        Duration::from_secs_f64(duration_ms / 1000.0)
    }

    fn initialize_history(&mut self, now: Instant) {
        // Starting a new scroll rather than extending one: imagine previous
        // events spaced as far apart as possible, which yields the maximum
        // duration.
        let max_delta = Duration::from_secs_f64(
            self.settings.max_duration.as_secs_f64() / self.settings.interval_ratio,
        );
        self.previous_event_times[0] = now - max_delta;
        self.previous_event_times[1] = self.previous_event_times[0] - max_delta;
        self.previous_event_times[2] = self.previous_event_times[1] - max_delta;
    }

    /// Builds a timing function that preserves the current velocity.
    fn timing_function(
        &self,
        current_position: Pixels,
        current_velocity: Pixels,
        destination: Pixels,
    ) -> KeySpline {
        if destination == current_position || self.settings.current_velocity_weighting == 0.0 {
            return KeySpline::new(
                0.0,
                0.0,
                1.0 - self.settings.stop_deceleration_weighting,
                1.0,
            );
        }

        let slope = distance(Pixels::ZERO, current_velocity) * self.duration.as_secs_f64()
            / distance(current_position, destination);
        let normalization = (1.0 + slope * slope).sqrt();
        let dt = 1.0 / normalization * self.settings.current_velocity_weighting;
        let dxy = slope / normalization * self.settings.current_velocity_weighting;
        KeySpline::new(
            dt,
            dxy,
            1.0 - self.settings.stop_deceleration_weighting,
            1.0,
        )
    }
}

fn distance(start: Pixels, end: Pixels) -> f64 {
    end.as_f32() as f64 - start.as_f32() as f64
}

fn lerp(start: Pixels, end: Pixels, progress: f64) -> Pixels {
    Pixels::from((start.as_f32() as f64 + distance(start, end) * progress) as f32)
}

fn clamp_offset(offset: Point<Pixels>, max_offset: Point<Pixels>) -> Point<Pixels> {
    offset.clamp(&point(-max_offset.x, -max_offset.y), &Point::default())
}

fn speed(velocity: Point<f32>) -> f32 {
    (velocity.x * velocity.x + velocity.y * velocity.y).sqrt()
}

/// Velocities of recent pan intervals, averaged into a release velocity.
///
/// Each axis is tracked independently, so movement along one axis does not
/// dilute the other's estimate. Movement is accumulated relative to the start
/// of the gesture, so only differences matter and no absolute scroll offset is
/// needed. Intervals shorter than [`PAN_MIN_SAMPLE_INTERVAL`] are folded into
/// the next sample, because dividing a tiny time delta makes the velocity
/// volatile.
#[derive(Debug, Default)]
struct PanVelocity {
    x: AxisVelocity,
    y: AxisVelocity,
}

impl PanVelocity {
    fn reset(&mut self) {
        self.x.reset();
        self.y.reset();
    }

    /// Records movement that the container actually applied.
    fn push(&mut self, now: Instant, applied: Point<Pixels>) {
        if applied.x != Pixels::ZERO {
            self.x.push(now, applied.x.as_f32());
        }
        if applied.y != Pixels::ZERO {
            self.y.push(now, applied.y.as_f32());
        }
    }

    /// Averages the still-relevant velocities at `now` and consumes the
    /// samples, as ending a gesture does.
    fn take_velocity(&mut self, now: Instant) -> Point<f32> {
        point(self.x.take_velocity(now), self.y.take_velocity(now))
    }

    /// The average of the queued velocities, for deciding whether a release
    /// could still glide. Does not consume the samples.
    fn average_velocity(&self) -> Point<f32> {
        point(self.x.average_velocity(), self.y.average_velocity())
    }
}

/// Velocity samples for one axis, in pixels per second.
#[derive(Debug, Default)]
struct AxisVelocity {
    queue: VecDeque<(Instant, f32)>,
    last_sample_time: Option<Instant>,
    last_sample_position: f32,
    /// Movement accumulated since the gesture began.
    distance: f32,
}

impl AxisVelocity {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn push(&mut self, now: Instant, applied: f32) {
        self.distance += applied;

        let Some(last_time) = self.last_sample_time else {
            self.last_sample_time = Some(now);
            self.last_sample_position = self.distance;
            return;
        };
        let elapsed = now.saturating_duration_since(last_time);
        if elapsed <= PAN_MIN_SAMPLE_INTERVAL {
            return;
        }

        let velocity = (self.distance - self.last_sample_position) / elapsed.as_secs_f32();
        self.last_sample_time = Some(now);
        self.last_sample_position = self.distance;
        self.queue.push_back((now, velocity));
        while self.queue.len() > PAN_VELOCITY_QUEUE_SIZE {
            self.queue.pop_front();
        }
    }

    /// Fewer than two relevant samples do not make a fling.
    fn take_velocity(&mut self, now: Instant) -> f32 {
        let mut velocity = 0.0;
        let mut count = 0;
        for (time, sample) in self.queue.drain(..) {
            if now.saturating_duration_since(time) < PAN_VELOCITY_RELEVANCE {
                velocity += sample;
                count += 1;
            }
        }
        if count > 1 {
            velocity / count as f32
        } else {
            0.0
        }
    }

    fn average_velocity(&self) -> f32 {
        if self.queue.len() < 2 {
            return 0.0;
        }
        self.queue.iter().map(|(_, sample)| sample).sum::<f32>() / self.queue.len() as f32
    }
}

/// Post-release momentum for a touchpad pan.
///
/// Each sample reports the movement since the previous one. The velocity
/// decays exponentially with friction, and the movement is the exact integral
/// of that decay, so the trajectory does not depend on the frame rate.
#[derive(Debug)]
struct Glide {
    /// In pixels per second.
    velocity: Point<f32>,
    last_sample: Instant,
}

impl Glide {
    fn new(now: Instant, velocity: Point<f32>) -> Self {
        Self {
            velocity,
            last_sample: now,
        }
    }

    fn sample(&mut self, now: Instant) -> Point<Pixels> {
        let elapsed_ms = now
            .saturating_duration_since(self.last_sample)
            .as_secs_f64()
            * 1000.0;
        self.last_sample = now;
        if elapsed_ms <= 0.0 {
            return Point::default();
        }

        let decay = (1.0 - GLIDE_FRICTION_PER_MS).powf(elapsed_ms) as f32;
        // Integral of `v0 * decay^t` over the interval, in seconds.
        let travel = (decay - 1.0) / (1.0 - GLIDE_FRICTION_PER_MS).ln() as f32 / 1000.0;
        let movement = (self.velocity * travel).map(px);
        self.velocity *= decay;
        // Each axis stops on its own once it is slow enough to be imperceptible.
        if self.velocity.x.abs() <= GLIDE_STOP_SPEED {
            self.velocity.x = 0.0;
        }
        if self.velocity.y.abs() <= GLIDE_STOP_SPEED {
            self.velocity.y = 0.0;
        }
        movement
    }

    fn velocity_at(&self, now: Instant) -> Point<f32> {
        let elapsed_ms = now
            .saturating_duration_since(self.last_sample)
            .as_secs_f64()
            * 1000.0;
        self.velocity * (1.0 - GLIDE_FRICTION_PER_MS).powf(elapsed_ms) as f32
    }

    fn is_finished(&self) -> bool {
        self.velocity == Point::default()
    }
}

/// One step of a smooth scroll.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScrollStep {
    /// Move to an absolute scroll offset.
    To(Point<Pixels>),
    /// Move by an amount relative to the current offset.
    By(Point<Pixels>),
}

impl ScrollStep {
    fn is_noop(&self) -> bool {
        match self {
            Self::To(_) => false,
            Self::By(delta) => *delta == Point::default(),
        }
    }
}

/// Per-scroll-container smooth scrolling state.
///
/// This owns the running motion and the scrollable range it is allowed to
/// reach. It is shared by every frame of the element, so a scroll event that
/// arrives mid-animation extends the existing curve instead of restarting it.
#[derive(Debug, Default)]
pub struct SmoothScrollState {
    physics: Option<SmoothScrollPhysics>,
    max_offset: Point<Pixels>,
    frame_scheduled: bool,
    glide: Option<Glide>,
    pan_velocity: PanVelocity,
    last_pan_event: Option<Instant>,
    /// Whether the platform reported the end of the pan. Later movement is
    /// then the platform's own momentum, which must not get another glide.
    pan_released: bool,
}

impl SmoothScrollState {
    /// Creates an inactive smooth scroll state with default physics settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds a wheel scroll delta into the animation. `current_offset` is the
    /// container's offset right now. `delta` uses the same sign convention as
    /// scroll offsets, so a downward wheel event has a negative `y`.
    pub fn update(&mut self, now: Instant, delta: Point<Pixels>, current_offset: Point<Pixels>) {
        // Carry a running glide's velocity into the new animation so the
        // transition does not feel like a stop.
        let carried_velocity = self
            .glide
            .as_ref()
            .map(|glide| glide.velocity_at(now))
            .unwrap_or_default();
        self.stop_pan();
        self.pan_released = false;

        let start = self
            .physics
            .as_ref()
            .map(|physics| physics.destination())
            .unwrap_or(current_offset);
        let destination = clamp_offset(start + delta, self.max_offset);

        if destination == current_offset {
            self.physics = None;
            return;
        }

        match self.physics.as_mut() {
            Some(physics) => physics.update(now, destination),
            None => {
                let mut physics =
                    SmoothScrollPhysics::new(now, current_offset, SmoothScrollSettings::default());
                physics.update_with_velocity(now, destination, carried_velocity.map(px));
                self.physics = Some(physics);
            }
        }
    }

    /// Feeds a touchpad pan delta into the state.
    ///
    /// The caller applies `delta` to its scroll offset immediately; this only
    /// records the movement. `phase` is the touch phase the platform reported
    /// for the event. Platforms that do not report phases may pass
    /// [`TouchPhase::Moved`] for every event; a pause in the stream then counts
    /// as the end of the gesture.
    ///
    /// Once the gesture ends, the velocity of the recent movement carries on
    /// as a glide, which the caller drives with [`drive_smooth_scroll`].
    pub fn update_pan(&mut self, now: Instant, delta: Point<Pixels>, phase: TouchPhase) {
        match phase {
            TouchPhase::Started => {
                self.cancel();
            }
            TouchPhase::Moved => {
                // New movement takes over from a glide or wheel animation.
                if delta != Point::default() {
                    self.glide = None;
                    self.physics = None;
                }
                if let Some(last) = self.last_pan_event
                    && now.saturating_duration_since(last) > PAN_RELEASE_DELAY
                {
                    // The previous stream already went quiet; start fresh so its
                    // samples don't skew this gesture's velocity.
                    self.pan_velocity.reset();
                    self.pan_released = false;
                }
            }
            TouchPhase::Ended => {
                self.pan_released = true;
            }
            TouchPhase::Cancelled => {
                self.cancel();
                return;
            }
        }

        self.pan_velocity.push(now, delta);
        self.last_pan_event = Some(now);

        // A duplicate end event should not cut a glide that already started.
        if phase == TouchPhase::Ended && self.glide.is_none() {
            self.release_pan(now);
        }
    }

    /// Advances the running motion to `now` and returns the step to apply.
    ///
    /// Returns `None` once there is nothing left to animate.
    pub fn tick(&mut self, now: Instant) -> Option<ScrollStep> {
        loop {
            if let Some(glide) = self.glide.as_mut() {
                let movement = glide.sample(now);
                if glide.is_finished() {
                    self.glide = None;
                }
                return Some(ScrollStep::By(movement));
            }

            if let Some(physics) = self.physics.as_mut() {
                let position = clamp_offset(physics.position_at(now), self.max_offset);
                if physics.is_finished(now) {
                    self.physics = None;
                }
                return Some(ScrollStep::To(position));
            }

            let last_event = self.last_pan_event?;
            if now.saturating_duration_since(last_event) >= PAN_RELEASE_DELAY {
                if self.pan_released {
                    // The platform's own momentum has run out; nothing to add.
                    self.stop_pan();
                    return None;
                }
                self.release_pan(now);
                continue;
            }

            if self.pan_may_glide() {
                // Keep frames coming until the release delay elapses.
                return Some(ScrollStep::By(Point::default()));
            }

            self.stop_pan();
            return None;
        }
    }

    /// Records the scrollable range as positive extents, retargeting the
    /// animation if it now reaches past the edge.
    ///
    /// Valid offsets range from `-max_offset` to `(0, 0)`.
    pub fn set_max_offset(&mut self, now: Instant, max_offset: Point<Pixels>) {
        self.max_offset = max_offset;
        if let Some(physics) = self.physics.as_mut() {
            let destination = clamp_offset(physics.destination(), max_offset);
            if destination != physics.destination() {
                physics.update(now, destination);
            }
        }
    }

    /// Stops any running animation immediately.
    pub fn cancel(&mut self) {
        self.physics = None;
        self.glide = None;
        self.pan_velocity.reset();
        self.last_pan_event = None;
        self.pan_released = false;
    }

    /// Stops a running glide, for example when the container cannot scroll any
    /// further in the glide's direction.
    pub fn stop_glide(&mut self) {
        self.glide = None;
    }

    /// Returns whether motion is currently running or waiting to glide.
    pub fn is_active(&self) -> bool {
        self.physics.is_some() || self.glide.is_some() || self.pan_may_glide()
    }

    fn pan_may_glide(&self) -> bool {
        !self.pan_released
            && self.last_pan_event.is_some()
            && speed(self.pan_velocity.average_velocity()) > GLIDE_MIN_SPEED
    }

    fn stop_pan(&mut self) {
        self.glide = None;
        self.pan_velocity.reset();
        self.last_pan_event = None;
    }

    fn release_pan(&mut self, now: Instant) {
        let mut velocity = self.pan_velocity.take_velocity(now);
        // No point carrying velocity into an axis that has nowhere to go.
        if self.max_offset.x == Pixels::ZERO {
            velocity.x = 0.0;
        }
        if self.max_offset.y == Pixels::ZERO {
            velocity.y = 0.0;
        }
        self.pan_velocity.reset();
        self.last_pan_event = None;
        if speed(velocity) > GLIDE_MIN_SPEED {
            self.glide = Some(Glide::new(now, velocity));
        }
    }
}

/// Advances the smooth scroll motion in `state` once per rendered frame,
/// passing each step to `apply` and notifying `view`.
///
/// Call this after [`SmoothScrollState::update`] or
/// [`SmoothScrollState::update_pan`]. Repeated calls are ignored while a frame
/// is already scheduled; the scheduled frame samples the latest state.
pub fn drive_smooth_scroll(
    state: Rc<RefCell<SmoothScrollState>>,
    view: EntityId,
    window: &mut Window,
    apply: impl Fn(ScrollStep, &mut Window, &mut App) + 'static,
) {
    drive_smooth_scroll_with(state, view, Rc::new(apply), window);
}

fn drive_smooth_scroll_with(
    state: Rc<RefCell<SmoothScrollState>>,
    view: EntityId,
    apply: Rc<dyn Fn(ScrollStep, &mut Window, &mut App)>,
    window: &mut Window,
) {
    if state.borrow().frame_scheduled {
        return;
    }
    state.borrow_mut().frame_scheduled = true;
    schedule_smooth_scroll_frame(state, view, apply, window);
}

fn schedule_smooth_scroll_frame(
    state: Rc<RefCell<SmoothScrollState>>,
    view: EntityId,
    apply: Rc<dyn Fn(ScrollStep, &mut Window, &mut App)>,
    window: &mut Window,
) {
    window.on_next_frame(move |window, cx| {
        let now = cx.background_executor().now();
        let step = {
            let mut state = state.borrow_mut();
            state.frame_scheduled = false;
            state.tick(now)
        };
        if let Some(step) = step {
            if !step.is_noop() {
                apply(step, window, cx);
                cx.notify(view);
            }
            drive_smooth_scroll_with(state, view, apply, window);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TouchPhase, px};

    fn assert_close(actual: Pixels, expected: Pixels) {
        assert!(
            (actual.as_f32() - expected.as_f32()).abs() < 0.01,
            "expected {expected:?}, got {actual:?}"
        );
    }

    #[test]
    fn key_spline_is_linear_when_control_points_are_on_the_diagonal() {
        let spline = KeySpline::new(0.0, 0.0, 1.0, 1.0);
        for x in [0.0, 0.1, 0.5, 0.9, 1.0] {
            assert!((spline.value(x) - x).abs() < 1e-9);
        }
    }

    #[test]
    fn key_spline_is_monotonic() {
        let spline = KeySpline::new(0.25, 0.1, 0.6, 1.0);
        let mut previous = spline.value(0.0);
        for step in 1..=100 {
            let value = spline.value(step as f64 / 100.0);
            assert!(value >= previous - 1e-9, "spline went backwards");
            previous = value;
        }
        assert!((previous - 1.0).abs() < 1e-9);
    }

    #[test]
    fn duration_adapts_to_event_rate() {
        let start = Instant::now();
        let mut physics =
            SmoothScrollPhysics::new(start, Point::default(), SmoothScrollSettings::default());

        physics.update(start, point(px(100.), px(0.)));
        assert_eq!(physics.duration, Duration::from_millis(200));

        // Faster events shorten the animation.
        physics.update(start + Duration::from_millis(50), point(px(150.), px(0.)));
        assert!(physics.duration < Duration::from_millis(200));

        // A burst of very fast events never goes below the minimum.
        let mut now = start + Duration::from_millis(50);
        for _ in 0..20 {
            now += Duration::from_millis(1);
            physics.update(now, point(px(200.), px(0.)));
        }
        assert_eq!(physics.duration, Duration::from_millis(50));
    }

    #[test]
    fn position_reaches_destination_and_finishes() {
        let start = Instant::now();
        let mut physics =
            SmoothScrollPhysics::new(start, Point::default(), SmoothScrollSettings::default());
        let destination = point(px(100.), px(-40.));
        physics.update(start, destination);

        assert_eq!(physics.position_at(start), Point::default());
        let halfway = physics.position_at(start + physics.duration / 2);
        assert!(halfway.x > px(0.) && halfway.x < px(100.));
        assert!(halfway.y < px(0.) && halfway.y > px(-40.));
        assert_eq!(
            physics.position_at(start + physics.duration + Duration::from_millis(1)),
            destination
        );
        assert!(
            physics.is_finished(start + physics.duration + Duration::from_millis(1)),
            "animation should be finished"
        );
        assert_eq!(
            physics.velocity_at(start + physics.duration + Duration::from_millis(1)),
            Point::default()
        );
    }

    #[test]
    fn extending_preserves_position_and_velocity() {
        let start = Instant::now();
        let mut physics =
            SmoothScrollPhysics::new(start, Point::default(), SmoothScrollSettings::default());
        physics.update(start, point(px(100.), px(0.)));

        let now = start + Duration::from_millis(80);
        let position_before = physics.position_at(now);
        let velocity_before = physics.velocity_at(now);

        physics.update(now, point(px(200.), px(0.)));

        assert_eq!(physics.start_position, position_before);
        let position_after = physics.position_at(now);
        assert_close(position_after.x, position_before.x);
        // The new curve starts at the preserved position with roughly the
        // preserved velocity.
        assert!(velocity_before.x > px(0.));
        assert!(physics.velocity_at(now).x > px(0.));
    }

    #[test]
    fn state_clamps_to_scrollable_range() {
        let start = Instant::now();
        let mut state = SmoothScrollState::default();
        state.set_max_offset(start, point(px(50.), px(0.)));
        state.update(start, point(px(-100.), px(0.)), Point::default());

        // The destination is clamped, so the animation ends at the edge.
        let mut now = start;
        let mut position = None;
        while let Some(ScrollStep::To(next)) = state.tick(now) {
            position = Some(next);
            now += Duration::from_millis(16);
        }
        assert_eq!(position, Some(point(px(-50.), px(0.))));
    }

    fn pan(state: &mut SmoothScrollState, now: Instant, delta: Point<Pixels>, phase: TouchPhase) {
        state.update_pan(now, delta, phase);
    }

    /// Pans quickly upward by 10px every 10ms and returns the time of the last
    /// event.
    fn fast_pan(state: &mut SmoothScrollState, start: Instant) -> Instant {
        state.set_max_offset(start, point(px(10_000.), px(10_000.)));
        let mut now = start;
        for _ in 0..5 {
            now += Duration::from_millis(10);
            pan(state, now, point(px(0.), px(-10.)), TouchPhase::Moved);
        }
        now
    }

    fn run_glide(state: &mut SmoothScrollState, start: Instant) -> Vec<Point<Pixels>> {
        let mut steps = Vec::new();
        let mut now = start;
        while let Some(step) = state.tick(now) {
            match step {
                ScrollStep::By(delta) => steps.push(delta),
                ScrollStep::To(position) => panic!("unexpected absolute step {position:?}"),
            }
            now += Duration::from_millis(8);
            assert!(steps.len() < 10_000, "glide never stopped");
        }
        steps
    }

    #[test]
    fn pan_velocity_averages_recent_samples() {
        let start = Instant::now();
        let mut state = SmoothScrollState::default();
        let last_event = fast_pan(&mut state, start);

        let velocity = state.pan_velocity.average_velocity();
        assert!(
            (velocity.y + 1000.).abs() < 1.,
            "expected about -1000px/s, got {velocity:?}"
        );
        assert_eq!(state.pan_velocity.take_velocity(last_event).y, velocity.y);
        // Taking the velocity ends the gesture's sample queue.
        assert_eq!(state.pan_velocity.average_velocity(), Point::default());
    }

    #[test]
    fn released_pan_glides_past_the_release_point_and_stops() {
        let start = Instant::now();
        let mut state = SmoothScrollState::default();
        let released_at = fast_pan(&mut state, start);
        pan(
            &mut state,
            released_at + Duration::from_millis(10),
            Point::default(),
            TouchPhase::Ended,
        );
        assert!(state.is_active());

        let steps = run_glide(&mut state, released_at);
        assert!(steps.len() > 3, "the glide should span several frames");
        let coasted: Pixels = steps.iter().map(|step| step.y).sum();
        assert!(
            coasted < px(-20.),
            "expected to coast well past the release point, moved {coasted:?}"
        );
        assert!(!state.is_active());
    }

    #[test]
    fn slow_pan_does_not_glide() {
        let start = Instant::now();
        let mut state = SmoothScrollState::default();
        let mut now = start;
        for _ in 0..5 {
            now += Duration::from_millis(50);
            pan(&mut state, now, point(px(0.), px(-1.)), TouchPhase::Moved);
        }
        pan(
            &mut state,
            now + Duration::from_millis(10),
            Point::default(),
            TouchPhase::Ended,
        );

        assert!(!state.is_active());
        assert_eq!(state.tick(now), None);
    }

    #[test]
    fn new_pan_input_stops_the_glide() {
        let start = Instant::now();
        let mut state = SmoothScrollState::default();
        let released_at = fast_pan(&mut state, start);
        pan(
            &mut state,
            released_at + Duration::from_millis(10),
            Point::default(),
            TouchPhase::Ended,
        );
        assert!(state.glide.is_some());

        pan(
            &mut state,
            released_at + Duration::from_millis(20),
            point(px(0.), px(-1.)),
            TouchPhase::Started,
        );
        assert!(state.glide.is_none());
    }

    #[test]
    fn glide_distance_is_frame_rate_independent() {
        fn coast(frame_ms: u64) -> Pixels {
            let start = Instant::now();
            let mut state = SmoothScrollState::default();
            let released_at = fast_pan(&mut state, start);
            pan(
                &mut state,
                released_at + Duration::from_millis(10),
                Point::default(),
                TouchPhase::Ended,
            );

            let mut total = px(0.);
            let mut now = released_at;
            while let Some(step) = state.tick(now) {
                if let ScrollStep::By(delta) = step {
                    total += delta.y;
                }
                now += Duration::from_millis(frame_ms);
            }
            total
        }

        let at_60hz = coast(16);
        let at_120hz = coast(8);
        assert!(
            (at_60hz - at_120hz).abs() < px(1.),
            "frame rate changed the distance: {at_60hz:?} vs {at_120hz:?}"
        );
    }

    #[test]
    fn quiet_pan_glides_without_a_reported_end() {
        let start = Instant::now();
        let mut state = SmoothScrollState::default();
        let last_event = fast_pan(&mut state, start);
        assert!(state.glide.is_none());

        // Frames keep the stream alive until the release delay passes.
        let mut now = last_event + Duration::from_millis(8);
        assert_eq!(state.tick(now), Some(ScrollStep::By(Point::default())));

        now = last_event + PAN_RELEASE_DELAY + Duration::from_millis(1);
        let steps = run_glide(&mut state, now);
        let coasted: Pixels = steps.iter().map(|step| step.y).sum();
        assert!(coasted < px(0.));
        assert!(!state.is_active());
    }

    #[test]
    fn duplicate_end_keeps_the_glide_running() {
        let start = Instant::now();
        let mut state = SmoothScrollState::default();
        let released_at = fast_pan(&mut state, start);
        pan(
            &mut state,
            released_at + Duration::from_millis(10),
            Point::default(),
            TouchPhase::Ended,
        );
        let velocity = state.glide.as_ref().unwrap().velocity;

        pan(
            &mut state,
            released_at + Duration::from_millis(20),
            Point::default(),
            TouchPhase::Ended,
        );

        assert_eq!(state.glide.as_ref().unwrap().velocity, velocity);
    }

    #[test]
    fn platform_momentum_does_not_start_a_second_glide() {
        let start = Instant::now();
        let mut state = SmoothScrollState::default();
        let last = fast_pan(&mut state, start);
        pan(
            &mut state,
            last + Duration::from_millis(10),
            Point::default(),
            TouchPhase::Ended,
        );
        assert!(state.glide.is_some());

        // Momentum from the platform arrives as movement after the end.
        for step in 1..=3 {
            pan(
                &mut state,
                last + Duration::from_millis(10 * step),
                point(px(0.), px(-10.)),
                TouchPhase::Moved,
            );
        }
        assert!(state.glide.is_none());

        // Once the platform's momentum goes quiet, nothing else glides.
        let quiet = last + Duration::from_millis(40) + PAN_RELEASE_DELAY + Duration::from_millis(1);
        assert_eq!(state.tick(quiet), None);
    }

    #[test]
    fn wheel_update_cancels_the_glide() {
        let start = Instant::now();
        let mut state = SmoothScrollState::default();
        let released_at = fast_pan(&mut state, start);
        pan(
            &mut state,
            released_at + Duration::from_millis(10),
            Point::default(),
            TouchPhase::Ended,
        );
        assert!(state.glide.is_some());

        state.update(
            released_at + Duration::from_millis(20),
            point(px(0.), px(-5.)),
            Point::default(),
        );
        assert!(state.glide.is_none());
    }
}
