# Anti-Bird System

A local, privacy-first computer vision service that watches a fixed outdoor camera stream for nesting or perching birds and activates a physical or visual **Deterrent** under strict safety rules.

## Language

**Protected Zone**:
A configured polygon region in the camera frame representing the outdoor structure (such as an air-conditioning unit, ledge, or eaves) being defended from nesting or perching birds.
_Avoid_: ROI, mask, trigger area, hotspot

**Confirmed Presence**:
A policy state reached when bird detections inside the **Protected Zone** meet a configured sliding-window count threshold within a window duration, filtering brief fly-bys while tolerating single-frame flicker.
_Avoid_: Validated detection, sustained sighting, debounce state

**Safety Veto**:
A full-frame safety rule that suppresses any **Deterrence Pulse** whenever a configured veto class (`person`, `cat`, `dog`) is detected anywhere in the camera frame, even outside the **Protected Zone**.
_Avoid_: Person block, human override, privacy mask

**Active Window**:
The configured local wall-clock time range during which a **Deterrent** is permitted to fire, keeping quiet hours uninterrupted.
_Avoid_: Schedule, operating hours, quiet mode

**Deterrent**:
The physical or visual bird-repelling hardware controlled by the system on the local LAN (for example, a device switched through a TP-Link Tapo smart plug in Phase 1).
_Avoid_: Scare device, repeller, actuator hardware

**Deterrence Pulse**:
A bounded, randomized activation command consisting of one or more relay-safe ON/OFF segments emitted by the policy engine to the **Deterrent** actuator interface.
_Avoid_: Trigger signal, zap, siren burst, relay toggle

**Annotated Snapshot**:
A human-inspection image of a captured camera frame with detection bounding boxes, labels/scores, and the **Protected Zone** polygon drawn directly onto the pixels.
_Avoid_: Debug image, overlay photo, training image

**Training Sample**:
A clean, unannotated camera frame paired with object-detection pre-labels and capture metadata, harvested for offline model fine-tuning without visual overlays baked into the pixels.
_Avoid_: Raw snapshot, dataset frame, harvest image

**Zone Override**:
A writable runtime definition of the **Protected Zone** edited through the local dashboard and layered over the read-only base configuration without mutating it.
_Avoid_: Dynamic config, UI config, live polygon
