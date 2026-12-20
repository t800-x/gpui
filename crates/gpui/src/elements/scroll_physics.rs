//! Smooth scrolling physics for discrete scroll inputs such as mouse wheels.
//!
//! Built-in scrollable elements use this module automatically for discrete
//! wheel events when reduced motion is not enabled. Custom scroll containers
//! can use it directly:
//!
//! - [`SmoothScrollState`] tracks an animation and clamps it to the
//!   container's scrollable range. Feed it deltas from scroll events with
//!   [`SmoothScrollState::update`] and schedule frames with
//!   [`drive_smooth_scroll`].
//! - [`SmoothScrollPhysics`] is the underlying adaptive curve, for containers
//!   that schedule frames themselves or customize [`SmoothScrollSettings`].
//!
//! Scroll offsets use GPUI's convention: the origin is `(0, 0)`, and scrolling
//! content down or right produces negative offsets bounded by `-max_offset`.

use std::{cell::RefCell, rc::Rc, time::Duration};

use gpui_scheduler::Instant;

use crate::{App, EntityId, Pixels, Point, Window, point};

const MIN_DURATION: Duration = Duration::from_millis(50);
const MAX_DURATION: Duration = Duration::from_millis(200);

const INTERVAL_RATIO: f64 = 2.0;

const CURRENT_VELOCITY_WEIGHTING: f64 = 0.25;

const STOP_DECELERATION_WEIGHTING: f64 = 0.4;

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
        if self.is_first_iteration {
            self.initialize_history(now);
        }

        let duration = self.compute_duration(now);
        let mut current_velocity = Point::default();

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

/// Per-scroll-container smooth scrolling state.
///
/// This owns the running animation and the scrollable range it is allowed to
/// reach. It is shared by every frame of the element, so a scroll event that
/// arrives mid-animation extends the existing curve instead of restarting it.
#[derive(Debug, Default)]
pub struct SmoothScrollState {
    physics: Option<SmoothScrollPhysics>,
    max_offset: Point<Pixels>,
    frame_scheduled: bool,
}

impl SmoothScrollState {
    /// Creates an inactive smooth scroll state with default physics settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds a scroll delta into the animation. `current_offset` is the
    /// container's offset right now. `delta` uses the same sign convention as
    /// scroll offsets, so a downward wheel event has a negative `y`.
    pub fn update(&mut self, now: Instant, delta: Point<Pixels>, current_offset: Point<Pixels>) {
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
                physics.update(now, destination);
                self.physics = Some(physics);
            }
        }
    }

    /// Advances the animation to `now` and returns the offset to apply.
    ///
    /// Returns `None` once there is no active animation.
    pub fn tick(&mut self, now: Instant) -> Option<Point<Pixels>> {
        let physics = self.physics.as_mut()?;
        let position = clamp_offset(physics.position_at(now), self.max_offset);
        if physics.is_finished(now) {
            self.physics = None;
        }
        Some(position)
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
    }

    /// Returns whether an animation is currently running.
    pub fn is_active(&self) -> bool {
        self.physics.is_some()
    }
}

/// Advances the smooth scroll animation in `state` once per rendered frame,
/// passing each sampled position to `apply` and notifying `view`.
///
/// Call this after [`SmoothScrollState::update`]. Repeated calls are ignored
/// while a frame is already scheduled; the scheduled frame samples the latest
/// state.
pub fn drive_smooth_scroll(
    state: Rc<RefCell<SmoothScrollState>>,
    view: EntityId,
    window: &mut Window,
    apply: impl Fn(Point<Pixels>, &mut Window, &mut App) + 'static,
) {
    drive_smooth_scroll_with(state, view, Rc::new(apply), window);
}

fn drive_smooth_scroll_with(
    state: Rc<RefCell<SmoothScrollState>>,
    view: EntityId,
    apply: Rc<dyn Fn(Point<Pixels>, &mut Window, &mut App)>,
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
    apply: Rc<dyn Fn(Point<Pixels>, &mut Window, &mut App)>,
    window: &mut Window,
) {
    window.on_next_frame(move |window, cx| {
        let now = cx.background_executor().now();
        let position = {
            let mut state = state.borrow_mut();
            state.frame_scheduled = false;
            state.tick(now)
        };
        if let Some(position) = position {
            apply(position, window, cx);
            cx.notify(view);
            drive_smooth_scroll_with(state, view, apply, window);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::px;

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
        while let Some(next) = state.tick(now) {
            position = Some(next);
            now += Duration::from_millis(16);
        }
        assert_eq!(position, Some(point(px(-50.), px(0.))));
    }
}
