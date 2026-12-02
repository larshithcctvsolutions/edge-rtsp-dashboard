# SCANALITIX Edge AI acceptance requirements

Confirmed on 22 November 2026.

| Area | Required behavior |
| --- | --- |
| Person identity window | One incident per person across all cameras for 15 minutes from the first sighting. A later sighting does not extend the window. Strong anonymous matches can share an incident. Uncertain matches remain separate. Clothing alone does not verify an identity. |
| Multiple people | One shared incident for people appearing together. Show a separate entry for each person. Two known people show both names. A known and an unknown person show the known name and a separate Unknown entry with its own enrollment crop. Never attach an unknown crop to the known person's profile automatically. |
| Evidence | Preserve each person's best usable crop, the scene image, and linked camera sightings. Prefer a full-body scene view when available, with the best partial view as fallback. Keep door, shutter, and tamper transitions independent of person incidents. |
| Processing | Target 5 sampled frames per second per camera. Prioritize person and hazard detection under load. Run age, gender, mask and helmet on eligible crops during tracking and on the saved event image. Report skipped and unavailable results separately. |
| Intrusion | Use inclusion zones where configured and full frame otherwise. Require two sampled person detections for full-frame intrusion. Tripwires only count IN and OUT. |
| Hazards | Confirm fire, smoke, weapon and fall over a short interval with checks specific to each model. Avoid reporting a single ambiguous frame as a confirmed hazard. |
| Age | Show an estimated age band only when supported by a usable face. Explain why the app could not estimate age when it has diagnostic evidence. |
| Camera tamper and availability | Built-in monitoring on every enabled camera, independent of model selection. Report angle changes and lens coverage after three seconds. Send one offline alert after ten seconds without a frame by default and one recovery alert when frames return. |
| Door and shutter | Record open and closed separately within three seconds of a clear physical transition on a calibrated view. Door and shutter have independent regions and references. Shutter calibration remains deferred until the shutter is in use. |
| Email | From 06:00 to 21:00 on the Pi clock, send batches of up to five events or send when five minutes elapse. Outside that period, send one email per event. Critical fire, smoke, weapon and fall alerts bypass daytime batching. |

## Release acceptance

- [x] Verify the 15-minute incident logic on the production Pi with isolated sighting data. The replay covered a shared group, separate person entries, strong and weak anonymous matches, and the exact cutoff. Automated tests also covered late snapshot identity resolution.
- [ ] Replay the same known person and a strong anonymous match across cameras within 15 minutes. Verify one incident per person and retained sightings.
- [ ] Replay two known people and a known-plus-unknown pair. Verify both entries and enrollment of the selected unknown crop.
- [ ] Check sampled frame rates, model reasons, hazard latency and failover under camera load.
- [ ] Reproduce lens cover, camera angle change and feed loss on a test camera.
- [x] Confirm door open and close operations function as expected (operator confirmed).
- [ ] Record measured transition times if three-second latency sign-off is required. Shutter calibration remains deferred until the shutter is in use.
- [ ] Verify grouped daytime mail, individual overnight mail and critical bypass against the delivery log.

## Dashboard and UI requirements

| Page | Confirmed design |
| --- | --- |
| Public home | Branded SCANALITIX entry page with general product information and a Sign in button. |
| Sign in | One sign-in card, with a separate verification step when MFA is enabled. |
| Dashboard | System health, cameras online, open alerts, people IN/OUT, and door/shutter status first. Show 24-hour activity, event types and hourly IN/OUT in the middle. Camera Stats and Recent Live go last. Show counts on hover or tap and open matching records in a table dialog. |
| Live Cameras | On-demand previews, a full-screen 2×2 grid, and diagnostics below each camera. |
| Events | One row per incident with all known names and separate Unknown badges. Incident details preserve per-person crops and camera sightings. Desktop shows fixed columns for the 11 models. Smaller screens open an expandable results view. |
| Snapshots | Show the best image per incident by default. Keep alternate views and clips inside the incident. |
| People | Known profiles and a dedicated Unknown review queue, with a separate enrollment crop for each unknown person. |
| AI Analytics and camera management | A camera list leading to per-camera models, zones, tripwires and door calibration, with a separate model catalog. |
| Settings | Tabs with common controls visible and Advanced controls collapsed. |
| Appearance and responsive layout | Follow the device theme by default with a manual light/dark override. White cards in light mode and charcoal cards in dark mode. Bottom navigation on phones, a collapsible sidebar on tablets and larger screens, and charts stacked as needed. |

The incident-based Events, Snapshots and People layouts depend on a persisted incident model with individual person records. Keep the existing sightings accessible until the incident workflow is verified.

## Site setup and delivery decisions

- Onboarding installs dependencies and drivers, clones the private repository, enables service auto-start, and prompts for site credentials. A missing Hailo should leave the app running on CPU with model availability and limitations visible.
- Private Tailscale access is the default when remote access is configured. Public HTTPS is a separate opt-in.
- External notification channels start disabled on a new site. Enter SMTP settings in the dashboard, send a test email, and then enable email delivery.
- Set the portal link in each Pi's email settings to that Pi's HTTPS dashboard URL. Alert emails use the configured link.
- Daytime mail uses one numbered table with one row and one matching attachment per event when a photo exists. Send five rows when a batch fills. At the five-minute deadline, send the available rows and photos. Report missing images in their own rows.
- If one person connects two open group incidents, keep the earliest incident and link the later incident's participants and sightings to it.
- A standard site backup includes settings, events, profiles, and calibration. Photos and clips are optional.
