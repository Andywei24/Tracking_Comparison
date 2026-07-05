# Tracking Comparison

First baseline: YOLO26l ball-only detection plus Deep-EIoU tracking on a football match video, with optional SAM3 fallback for difficult airborne or occluded ball segments.

## Setup

```powershell
pip install -r requirements.txt
```

Place checkpoints at the paths configured in `configs/yolo26l_deep_eiou_ball.yaml`:

- `checkpoints/yolo26l.pt`
- SAM3 defaults to the local Hugging Face cache checkpoint at `C:\Users\Andy\.cache\huggingface\hub\models--facebook--sam3\snapshots\3c879f39826c281e95690f02c7821c4de09afae7\sam3.pt`

The current YOLO26l checkpoint is a one-class model with names `{0: 'item'}`, so the default config uses `detector.class_ids: [0]`. If you switch to a different checkpoint, update `detector.class_ids` or `detector.class_names`.

## Run

```powershell
python run_ball_tracking.py --video D:\path\to\match.mp4 --device auto
```

After a baseline run has produced `detections.csv` and `tracks_mot.txt`, rerun only the SAM3 refinement/fusion stage:

```powershell
python run_ball_tracking.py --video D:\path\to\match.mp4 --device auto --output-dir outputs\comparison --refine-only
```

Outputs are written to `outputs/<video_stem>/`:

- `tracks_mot.txt`: MOTChallenge rows, `frame,id,x,y,w,h,score,-1,-1,-1`
- `detections.csv`: filtered YOLO ball detections
- `annotated.mp4`: video with ball track boxes and IDs
- `sam3_tracks.csv`: SAM3 fallback rows for hard windows
- `tracks_fused_mot.txt`: single-ID fused ball track, using SAM3 inside hard windows
- `fusion_report.json`: hard-window and fusion diagnostics
- `annotated_fused.mp4`: fused single-ID visualization

The default config uses `output.target_fps: 25`. For a 50 FPS input video, YOLO, tracking, SAM3 refinement, MOT files, and output videos are generated on a 25 FPS sampled timeline. Set `output.target_fps: null` to process at the native video FPS.

## Notes

The Deep-EIoU tracker code is vendored from the official repository:
<https://github.com/hsiangwei0903/Deep-EIoU>

ReID is disabled by default because the target is the ball, not player identity. If you enable `tracker.WITH_REID`, install `torchreid` and provide the configured ReID checkpoint.

SAM3 is loaded from `D:\Thesis\sam3` by default. Set `sam3.enabled: false` to run only the YOLO26 + Deep-EIoU baseline.

SAM3 hard windows are triggered by missing YOLO detections, frames where YOLO detects the ball but Deep-EIoU outputs no track, and suspicious baseline tracks that look like wrong-object detections. Suspicious tracks are detected with motion and box-size outlier checks. ID-switch triggering is disabled by default with `sam3.trigger_id_switch_enabled: false`, because the ball is small and fast enough that Deep-EIoU ID changes are not a reliable signal for when SAM3 should run.

SAM3 fallback uses `sam3.prompt_mode: text` by default, matching the standalone SAM3 ball-tracking script. This avoids seeding SAM3 with a stale or wrong YOLO/Deep-EIoU box when the ball is airborne or occluded. Set `sam3.prompt_mode: auto` to prefer an anchor box when one is available.

Inside suspicious hard frames, the fused output prefers SAM3. If SAM3 does not return a valid ball for that frame, the default `sam3.suspicious_fallback_policy: gap` leaves the fused MOT row empty instead of preserving a false trajectory.

The expanded SAM3 window is used as temporal context, but the default `sam3.sam3_fusion_policy: hard_frames_only` only lets SAM3 replace YOLO/Deep-EIoU on the frames that actually triggered the hard-window logic. This keeps YOLO in charge on normal frames and prevents SAM3 false positives, such as player feet, from taking over a whole window.

SAM3 rows below `sam3.sam3_min_fusion_score` are rejected during fusion. With the default gap policy, low-confidence SAM3 detections leave the ball empty for that frame instead of drawing an unstable wrong-object trajectory.

This first baseline intentionally omits SoccerNetGSR field registration, jersey classification, IDATR, and JSON conversion. Those can be added later as separate comparison stages.
