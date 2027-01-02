//! A mouse pointer moved by the program instead of by a hand, for checks: a script then clicks
//! the same buttons, things and ground a player does, by the same way.

use crate::input::Input;
use egui::{pos2, Event, Modifiers, PointerButton, Pos2};
use glam::Vec2;
use winit::event::MouseButton as Raw;

/// Where the played pointer is and what it holds, from the next frame on
/// ([`crate::world::World::play_pointer`]). Moving it with `right` held turns a view that
/// turns by [`Input::look_delta`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlayedPointer {
    /// Pixels from the window's top left, as [`Input::cursor`].
    pub at: Vec2,
    pub left: bool,
    pub right: bool,
}

/// What the real mouse did this frame counts for nothing: `now` takes its place in `input`, and the
/// events that come back take its place in the UI's ([`put`]). `before` is what was played the frame
/// before; `scale` is pixels to a UI point.
pub(crate) fn play(
    before: &mut Option<PlayedPointer>,
    now: Option<PlayedPointer>,
    input: &mut Input,
    scale: f32,
) -> Option<Vec<Event>> {
    let was = std::mem::replace(before, now);
    if was.is_none() && now.is_none() {
        return None;
    }
    let held = was.unwrap_or_default();
    let hand = now.unwrap_or(PlayedPointer {
        at: held.at,
        ..Default::default()
    });
    let at: Pos2 = pos2(hand.at.x / scale, hand.at.y / scale);
    input.clear_pointer();
    input.set_cursor(now.map(|p| (p.at.x, p.at.y)));
    let mut events = vec![Event::PointerMoved(at)];
    if was.is_some() {
        let moved = hand.at - held.at;
        input.add_mouse_delta(moved.x, moved.y);
    }
    for (button, raw, was_down, down) in [
        (PointerButton::Primary, Raw::Left, held.left, hand.left),
        (PointerButton::Secondary, Raw::Right, held.right, hand.right),
    ] {
        if down {
            input.hold_mouse_button(raw, !was_down);
        }
        if down != was_down {
            events.push(Event::PointerButton {
                pos: at,
                button,
                pressed: down,
                modifiers: Modifiers::NONE,
            });
        }
    }
    if now.is_none() {
        events.push(Event::PointerGone);
    }
    Some(events)
}

/// Puts the played pointer's events in the place of the real one's.
pub(crate) fn put(events: &mut Vec<Event>, played: Vec<Event>) {
    events.retain(|e| {
        !matches!(
            e,
            Event::PointerMoved(_)
                | Event::PointerButton { .. }
                | Event::PointerGone
                | Event::MouseMoved(_)
        )
    });
    events.extend(played);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::MouseButton;

    #[test]
    fn a_played_pointer_clicks_once_drags_and_gives_the_mouse_back() {
        let (mut before, mut input) = (None, Input::new());
        let mut step = |now: Option<PlayedPointer>, input: &mut Input| {
            input.end_frame();
            let mut events = vec![Event::PointerMoved(pos2(1.0, 1.0))];
            if let Some(played) = play(&mut before, now, input, 2.0) {
                put(&mut events, played);
            }
            events
        };
        let hand = |x: f32, left, right| {
            Some(PlayedPointer {
                at: Vec2::new(x, 40.0),
                left,
                right,
            })
        };
        let presses = |events: &[Event]| {
            let of = |e: &Event| match e {
                Event::PointerButton { pressed, .. } => Some(*pressed),
                _ => None,
            };
            events.iter().filter_map(of).collect::<Vec<_>>()
        };
        let events = step(hand(100.0, true, false), &mut input);
        assert_eq!(events[0], Event::PointerMoved(pos2(50.0, 20.0)));
        assert_eq!(presses(&events), [true]);
        assert!(input.mouse_clicked(MouseButton::Left));
        assert_eq!(input.mouse_delta(), Vec2::ZERO, "it came from nowhere");
        // Held is no second click.
        assert!(presses(&step(hand(100.0, true, false), &mut input)).is_empty());
        assert!(input.mouse_down(MouseButton::Left) && !input.mouse_clicked(MouseButton::Left));
        assert_eq!(
            presses(&step(hand(100.0, false, true), &mut input)),
            [false, true]
        );
        assert!(!input.mouse_down(MouseButton::Left) && input.mouse_down(MouseButton::Right));
        step(hand(130.0, false, true), &mut input);
        assert_eq!(input.mouse_delta(), Vec2::new(30.0, 0.0));
        // Given back: nothing is held, and then the real mouse counts again.
        assert_eq!(presses(&step(None, &mut input)), [false]);
        assert!(!input.mouse_down(MouseButton::Right) && input.cursor().is_none());
        let events = step(None, &mut input);
        assert_eq!(events, [Event::PointerMoved(pos2(1.0, 1.0))]);
    }
}
