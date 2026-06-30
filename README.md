# Tracking Comparison

First baseline: YOLO26l ball-only detection plus Deep-EIoU tracking on a football match video.

## Setup

```powershell
pip install -r requirements.txt
pip install git+https://github.com/KaiyangZhou/deep-person-reid.git
```

Place checkpoints at the paths configured in `configs/yolo26l_deep_eiou_ball.yaml`:

- `checkpoints/yolo26l.pt`
- `checkpoints/osnet_x1_0_market_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip.pth`

The current YOLO26l checkpoint is a one-class model with names `{0: 'item'}`, so the default config uses `detector.class_ids: [0]`. If you switch to a different checkpoint, update `detector.class_ids` or `detector.class_names`.

## Run

```powershell
python run_ball_tracking.py --video D:\path\to\match.mp4 --device auto
```

Outputs are written to `outputs/<video_stem>/`:

- `tracks_mot.txt`: MOTChallenge rows, `frame,id,x,y,w,h,score,-1,-1,-1`
- `detections.csv`: filtered YOLO ball detections
- `annotated.mp4`: video with ball track boxes and IDs

## Notes

The Deep-EIoU tracker code is vendored from the official repository:
<https://github.com/hsiangwei0903/Deep-EIoU>

This first baseline intentionally omits SoccerNetGSR field registration, jersey classification, IDATR, and JSON conversion. Those can be added later as separate comparison stages.
