import os
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from moviepy.editor import VideoFileClip
import subprocess
import torchvision
import math
from PIL import Image
import mediapipe as mp
import csv

# ============================================================

YOUTUBE_URL = "https://www.youtube.com/watch?v=8GxqvnQyaxs"
START_SECONDS = 35.0
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

RAW_MP4 = OUTPUT_DIR / "raw_youtube.mp4"
CLIPPED_MP4 = OUTPUT_DIR / "clip_from_35s.mp4"
RESULT_MP4 = OUTPUT_DIR / "gaze_result.mp4"
RESULT_CSV = OUTPUT_DIR / "gaze_tracks.csv"
WEIGHTS = "models/L2CSNet_gaze360.pkl"

ARROW_LEN = 120
FACE_SCALE = 1.6
TEMP = 1.5
SMOOTH_ALPHA = 0.65
IOU_THRESHOLD = 0.35
KEEP_ALIVE_FRAMES = 5
USE_CUDA = torch.cuda.is_available()

# ============================================================
# L2CS Model Definition
class L2CS(nn.Module):
    def __init__(self, block, layers, num_bins):
        self.inplanes = 64
        super(L2CS, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc_yaw_gaze = nn.Linear(512 * block.expansion, num_bins)
        self.fc_pitch_gaze = nn.Linear(512 * block.expansion, num_bins)
        self.fc_finetune = nn.Linear(512 * block.expansion + 3, 3)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        pre_yaw_gaze =  self.fc_yaw_gaze(x)
        pre_pitch_gaze = self.fc_pitch_gaze(x)
        return pre_yaw_gaze, pre_pitch_gaze

def getArch(arch, bins):
    if arch == 'ResNet18':
        model = L2CS(torchvision.models.resnet.BasicBlock,[2,2,2,2], bins)
    elif arch == 'ResNet34':
        model = L2CS(torchvision.models.resnet.BasicBlock,[3,4,6,3], bins)
    elif arch == 'ResNet101':
        model = L2CS(torchvision.models.resnet.Bottleneck,[3,4,23,3], bins)
    elif arch == 'ResNet152':
        model = L2CS(torchvision.models.resnet.Bottleneck,[3,8,36,3], bins)
    else:
        model = L2CS(torchvision.models.resnet.Bottleneck,[3,4,6,3], bins)
    return model

def load_model(weights_path):
    model = getArch('ResNet50', 90)
    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    if USE_CUDA:
        model = model.to('cuda')
    return model

model = load_model(WEIGHTS)
print("✅ Model loaded successfully!")

# ============================================================
transformations = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ============================================================
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB-xA)
    interH = max(0, yB-yA)
    interArea = interW*interH
    boxAArea = max(0,(boxA[2]-boxA[0]))*max(0,(boxA[3]-boxA[1]))
    boxBArea = max(0,(boxB[2]-boxB[0]))*max(0,(boxB[3]-boxB[1]))
    denom = float(boxAArea+boxBArea-interArea) if (boxAArea+boxBArea-interArea)>0 else 1.0
    return interArea/denom

def expand_box(x1,y1,x2,y2, scale,W,H):
    cx,cy = (x1+x2)/2,(y1+y2)/2
    w,h = (x2-x1)*scale,(y2-y1)*scale
    nx1,nx2 = int(max(0,cx-w/2)), int(min(W,cx+w/2))
    ny1,ny2 = int(max(0,cy-h/2)), int(min(H,cy+h/2))
    return nx1,ny1,nx2,ny2

def apply_clahe(bgr):
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)
    y,u,v = cv2.split(yuv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    y = clahe.apply(y)
    yuv = cv2.merge((y,u,v))
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

def assign_ids(prev_tracks, detections, prev_lost, iou_threshold=0.35, next_id_start=0):
    assigned = {}
    used_ids, used_det = set(), set()
    for det_idx, det in enumerate(detections):
        best_iou, best_id = 0, None
        for tid,tb in prev_tracks.items():
            ov = iou(tb,det)
            if ov>best_iou and ov>=iou_threshold and tid not in used_ids:
                best_iou,best_id=ov,tid
        if best_id is not None:
            assigned[best_id] = det
            used_ids.add(best_id)
            used_det.add(det_idx)
    next_id = max(list(prev_tracks.keys())+[-1])+1 if prev_tracks else next_id_start
    for det_idx,det in enumerate(detections):
        if det_idx not in used_det:
            assigned[next_id] = det
            next_id +=1
    new_lost = {}
    for tid in prev_tracks:
        if tid not in assigned:
            if prev_lost.get(tid,0)<KEEP_ALIVE_FRAMES:
                assigned[tid]=prev_tracks[tid]
                new_lost[tid]=prev_lost.get(tid,0)+1
    return assigned,new_lost,next_id

def direction_from_angles(yaw_deg,pitch_deg,yaw_thr=15,pitch_thr=10):
    if abs(yaw_deg)<=yaw_thr and abs(pitch_deg)<=pitch_thr: return 'forward'
    if yaw_deg>yaw_thr: return 'right'
    if yaw_deg<-yaw_thr: return 'left'
    if pitch_deg<-pitch_thr: return 'up'
    if pitch_deg>pitch_thr: return 'down'
    return 'forward'

# ============================================================
def download_video():
    if not RAW_MP4.exists():
        cmd = f'yt-dlp -f mp4 -o "{RAW_MP4}" {YOUTUBE_URL}'
        subprocess.run(cmd,shell=True,check=True)

def clip_video():
    if not CLIPPED_MP4.exists():
        with VideoFileClip(str(RAW_MP4)) as clip:
            new_clip = clip.subclip(START_SECONDS, START_SECONDS+10)
            new_clip.write_videofile(str(CLIPPED_MP4),codec="libx264")

# ============================================================
def process_video():
    cap = cv2.VideoCapture(str(CLIPPED_MP4))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W,H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(RESULT_MP4),fourcc,fps,(W,H))

    mp_fd = mp.solutions.face_detection
    detector = mp_fd.FaceDetection(model_selection=1,min_detection_confidence=0.5)

    tracks = {}      # id -> bbox
    lost_frames = {} # id -> frames lost
    next_id = 0
    last_angles = {} # id -> (yaw,pitch)

    with open(RESULT_CSV,'w',newline='',encoding='utf-8') as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(['frame','id','x1','y1','x2','y2','yaw_deg','pitch_deg','direction'])

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            res = detector.process(rgb)
            detections=[]
            if res.detections:
                for d in res.detections:
                    bbox = d.location_data.relative_bounding_box
                    x1 = int(max(0,bbox.xmin)*W)
                    y1 = int(max(0,bbox.ymin)*H)
                    x2 = int(min(1.0,bbox.xmin+bbox.width)*W)
                    y2 = int(min(1.0,bbox.ymin+bbox.height)*H)
                    detections.append([x1,y1,x2,y2])

            if detections:
                tracks,lost_frames,next_id = assign_ids(tracks,detections,lost_frames,IOU_THRESHOLD,next_id)
            else:
                tracks,lost_frames,next_id = assign_ids(tracks,[],lost_frames,IOU_THRESHOLD,next_id)

            face_imgs,face_ids,face_centers=[],[],[]
            for tid,(x1,y1,x2,y2) in tracks.items():
                x1s,y1s,x2s,y2s = expand_box(x1,y1,x2,y2,FACE_SCALE,W,H)
                face = frame[y1s:y2s,x1s:x2s]
                if face.size==0: continue
                face = apply_clahe(face)
                face_imgs.append(transformations(cv2.cvtColor(face,cv2.COLOR_BGR2RGB)))
                face_ids.append(tid)
                face_centers.append((int((x1+x2)/2),int((y1+y2)/2)))

            yaw_list,pitch_list=[],[]
            if face_imgs:
                batch = torch.stack(face_imgs)
                if USE_CUDA: batch = batch.to('cuda')
                with torch.no_grad():
                    yaw_pred,pitch_pred = model(batch)
                    yaw_prob = torch.softmax(yaw_pred/TEMP,dim=1)
                    pitch_prob = torch.softmax(pitch_pred/TEMP,dim=1)
                    idx_tensor = torch.arange(90,dtype=torch.float32)
                    if USE_CUDA: idx_tensor = idx_tensor.to('cuda')
                    yaw_deg = torch.sum(yaw_prob*idx_tensor,dim=1)*4-180
                    pitch_deg = torch.sum(pitch_prob*idx_tensor,dim=1)*4-180
                    yaw_list = yaw_deg.cpu().numpy().tolist()
                    pitch_list = pitch_deg.cpu().numpy().tolist()

            for i,tid in enumerate(face_ids):
                x1,y1,x2,y2 = tracks[tid]
                cx,cy = face_centers[i]
                ydeg = float(yaw_list[i]) if i<len(yaw_list) else 0.0
                pdeg = float(pitch_list[i]) if i<len(pitch_list) else 0.0
                ydeg = max(-179.0,min(179.0,ydeg))
                pdeg = max(-89.0,min(89.0,pdeg))
                if tid in last_angles:
                    py,pp = last_angles[tid]
                    ydeg = SMOOTH_ALPHA*py+(1-SMOOTH_ALPHA)*ydeg
                    pdeg = SMOOTH_ALPHA*pp+(1-SMOOTH_ALPHA)*pdeg
                last_angles[tid]=(ydeg,pdeg)
                direction = direction_from_angles(ydeg,pdeg)

                yaw, pitch = np.radians(ydeg), np.radians(pdeg)
                dx, dy = int(ARROW_LEN*(-np.cos(pitch)*np.sin(yaw))), int(ARROW_LEN*(-np.sin(pitch)))
                endpoint = (cx+dx,cy+dy)

                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,170,255),2)
                cv2.arrowedLine(frame,(cx,cy),endpoint,(0,0,255),3,tipLength=0.3)
                cv2.putText(frame,f'ID {tid} | {direction}',(x1,max(0,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
                cv2.putText(frame,f'Yaw {ydeg:.0f} Pitch {pdeg:.0f}',(x1,min(H-5,y2+20)),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),2)

                writer.writerow([frame_idx,tid,x1,y1,x2,y2,f'{ydeg:.2f}',f'{pdeg:.2f}',direction])

            out.write(frame)
            frame_idx+=1

    cap.release()
    out.release()
    print(f"🎥 Saved result: {RESULT_MP4}\n📝 CSV log: {RESULT_CSV}")

# ============================================================
if __name__=="__main__":
    download_video()
    clip_video()
    process_video()
