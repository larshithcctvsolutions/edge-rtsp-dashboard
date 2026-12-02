# Request audit through 22 November 2026

This audit covers the requests visible in this chat. Status distinguishes deployed changes, evidence from the repository or device, and checks that still need footage, another device, or repository access.

## Edge RTSP AI

| Request | Status and evidence |
|---|---|
| Remove the unusable AI Analytics Master Table button from Cameras | Implemented. Live Cameras keeps its per-camera Rules shortcut. |
| Adopt the reference dashboard, card palette, pre-login home page, camera management, and AI model values | Implemented in Edge RTSP AI. The current app has the entry page, management and analytics views, and themed cards. Complete visual comparison against every authenticated iPortal page was not established. |
| Retry access to iPortal in Chrome and inspect the reference screens | Unverified. The screenshots informed the changes. Full authenticated access and a page-by-page reference audit are not confirmed. |
| Remove the Overview heading, keep SCANALITIX EDGE AI, and use the logo for sidebar collapse | Implemented in the dashboard. |
| Move camera statistics and recent live events to the end | Implemented. They appear in the final Live operations & events section. |
| Open filtered event-value lists from charts and show counts on hover | Implemented for chart breakdowns and hourly bars. The hourly IN/OUT views use direction, time, and camera filters, and show snapshot thumbnails. The 12:00 IN and OUT lists were checked against stored events. |
| Fix dark/light switching and the remaining dark card surfaces | Theme fixes are deployed. Cards use white in light mode and charcoal in dark mode. A full visual sweep of every component in both themes was not completed. |
| Compact pages, text, icons and Events at normal browser zoom | Desktop density and smaller event previews are deployed. Events use a single-line detection preview, with sideways overflow and an All results viewer for details. |
| Support phones, tablets, desktop and TVs | Responsive navigation, camera wall and card layouts are deployed. Physical phone, tablet and TV coverage remains unverified. |
| Snapshots grid 10 across, four rows per page | Implemented as a 40-image default, with fewer columns on narrower screens. |
| Bulk-select and delete Events and Snapshots with their related video and images | Deployed. Both pages use event deletion, which removes associated media. A late clip written after deletion is cleaned up. No production event was deleted for this audit. |
| Move the powered-by badge off pagination and controls | Deployed. The label sits below the content. |
| Save tripwires across refresh, support one-way alerts, display arrows and correct counts | Deployed. The save endpoint was verified with a temporary disabled wire. Crossing arrows and combined zone/tripwire counts are present. One-way alert settings still retain both directions for footfall. |
| Show per-camera zone/tripwire details, separate door and detection regions, and make fullscreen camera-only | Deployed. The door/shutter editor is separate from detection ROI and tripwires. Fullscreen targets the camera wall. |
| Door calibration, 25% partial-open alert, separate close alert, and missing door events | CAM07 and CAM08 calibration matches their current regions. CAM07 was rebuilt from an archived open frame in this audit. CAM09 is missing a clear open reference. The 25% rule estimates visual change relative to the two references. CAM07 produced both transitions in replay. CAM08 classified an archived open/close event pair correctly. Fresh physical cycles and alert delivery still need testing. |
| Fix cropped and blurry person evidence while retaining partial events | Deployed. Selection prefers an in-frame person and can replace the evidence shortly after the event. The app retains partial evidence when a better frame is unavailable. Camera blur and occlusion still need footage-based validation. |
| Reduce duplicate person events and handle unclear or mismatched face photos | Tracking and identity safeguards exist, and profiles support image review. The reported duplicate and disputed face match were not independently confirmed or relabeled. |
| Fix children missed or logged as gun, slippers flagged as gun, and helmet carried versus worn | Tightened the weapon gate and separated person snapshot overlays from alert-zone filtering. PPE badges prefer saved-image results and distinguish carried helmets. The supplied seated-child frame returned a 75% CPU person detection outside CAM08's intrusion zone. Accuracy across new scenes remains unverified. |
| Fire missed in lighter test, sunlight false alerts, and full-frame fire/smoke | Fire/smoke use the full frame and bypass camera ROI and tripwires. The fire cutoff rejects the documented 46% result. Lower-confidence lighter-sized fires and production false positives still need labeled footage. |
| Show 11 selected analytics everywhere and use Hailo where possible | Selection counts include ten inference models and the separate door/shutter rule. Supported HEFs use Hailo where configured. CPU-backed or event-only analytics remain distinguishable. All 11 running on Hailo was not achieved. |
| Hailo fallback, CPU capacity, per-camera diagnostics and night detection | Timeout-based CPU fallback, a Hailo retry, grayscale contrast enhancement, and frame/reconnect diagnostics are deployed. Simulated failover and CPU weight inference passed. Physical accelerator failure, sustained multi-camera CPU performance, and intermittent missed events remain open. |
| Professional automated emails and day/night grouping | Deployed. Notification settings default to up to five events per email from 06:00 to 21:00 Pi time and one event per email outside that window. This schedule was boundary-tested without sending mail. |
| Public HTTPS via Tailscale and new-device setup in the dashboard | The reference Pi has a working Funnel URL. System Settings includes Tailscale connection, approval and publish controls. A fresh Pi needs Tailscale installed, operator authorization, and any required tailnet approval. |
| Email OTP, rejected-login email, app password recovery, trusted device and restart behavior | Implemented. Five-minute OTP, rejected-login alert settings, SMTP testing, trusted HTTPS browser approval until midnight or restart, and restart session invalidation were added. App password recovery is documented. The previous hard-refresh login race was fixed and the trust flow was tested with simulated mail. |
| Review the latest 100 events and audit frontend-to-backend | The previous audit inspected 100 stored events, including detection status and media. It verified seven page routes and the main API endpoints, inspected Overview and Live Cameras visually, and fixed the clip writer. The remaining visual page/card audit is incomplete. |
| Measure precision, recall and false alerts per camera-hour, targeting 99% | Scoring tooling and instructions are in the repository. Four reviewed events gave 75% precision among those four only. No independent labeled day/IR benchmark was found. Recall, false alerts per camera-hour and the 99% target remain unverified. |
| Prepare production onboarding, include drivers and models, document private cloning and boot startup | The read-only deploy-key workflow, model setup and hardware dependencies are documented. The new one-file bootstrap contains no credentials and installs the OS-matched Hailo packages before cloning and enabling the service. Bundled driver archives are separate from the kernel packages. A fresh-device onboarding run is unverified. |
| Pick a Pi image and size camera capacity | Raspberry Pi OS Lite 64-bit Trixie is the baseline. Two cameras at 5 AI FPS were the verified starting configuration. The reference Pi now has a third configured camera, but sustained three- or four-camera performance and failover capacity are unverified. |
| Commit latest frontend/backend and push for production | Latest confirmed commit is `88d0a9c`. The local branch is three commits ahead of the last known `origin/main`. The subsequent bootstrap, door and bulk-delete updates are deployed or present locally and uncommitted. A production push was not verified. |

## Other repositories and devices

| Request | Status and evidence |
|---|---|
| Use D rather than E for project clones and keep the Resource drivers | Local D contains the working clones and Resource platform folders. Completeness against all GitHub repositories was not verified. |
| Consolidate Vivek/Pavan Inventory into Stock Delivery Boy Track and verify safe deletion | The Stock checkout contains commit `ab86c8f`, which imported the latest Pavan Inventory and Android source. No matching top-level old inventory folder was found on D. Any independent archive or GitHub repository was not rechecked. |
| Explain `.pnpm-store` | It is pnpm's dependency cache. It remains on D and is separate from the project checkouts. |
| Merge Command Center, Pinger, and Sensor Event Dashboard for Pi deployment | Command Center contains integration commit `2f07236` for the NOC and LoRa updates. Raspberry Pi and Banana Pi feature parity, the simulator modal, and the NOC tab were not re-tested in this audit. |
| Raspberry/Banana Pi deployment, only the merged service, autostart, and dashboard access | Earlier requirements recorded. The later instruction was to leave the Banana Pi alone. This audit made no changes there and did not recheck its services, login, or credentials. |
| Remove Pinger and Sensor Event Dashboard from D and GitHub, retain the merged repo | Both standalone folder names are absent from D. Command Center remains locally. GitHub deletion of the two standalone repositories was not verified. |
| Apply Edge RTSP styling across all repos and push missing work | Edge theme updates are implemented. Several other local checkouts have tracked changes. Theme parity, feature parity, and pushes across those repositories were not verified. |

## Release verification

- [x] Reviewed the changed frontend and backend files against their call paths. Traced RTSP capture, model results, tracking, detection zones and tripwires, event persistence, snapshot selection, clip playback, and gallery filtering.
- [x] Reconciled regression tests with the current contract. Intrusion events and tripwire counts are independent. Identity cooldowns mute repeat notifications while retaining sightings.
- [x] Fixed periodic event writes so they preserve acknowledgement. The snapshot update also verifies it is attaching evidence to the same event ID.
- [x] Backend compilation and repository test suite passed. Frontend lint and production build passed. The built assets are included in Git.
- [x] CAM08 live door test produced a person event, a separate open event, and a separate close event. Site-specific calibration remains on the Pi.
- [ ] Shutter calibration and a physical cycle, deferred until the shutter is in use.
- [ ] Labeled day and IR fall and person replays, Hailo failover under load, and fullscreen visual checks across physical devices.
- [ ] Separate viewer permissions, public admin MFA enforcement, and a spare-Pi restore drill.
