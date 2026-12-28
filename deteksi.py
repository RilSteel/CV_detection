from pathlib import Path
from datetime import datetime
import argparse
import shutil

import pandas as pd
from ultralytics import YOLO

# Conf Project

ROOT = Path(__file__).resolve().parent


NIM = '310124023851'

DATA_INDEX = ROOT / 'data' / 'processed' / 'main_index.csv'

IMG_SIZE = 640

DEVICE = 'cpu'

# Conf Project End


# Arg Parser

parser = argparse.ArgumentParser()

parser.add_argument('--foto', type=str, default=None)

parser.add_argument(
    '--model', 
    choices=['yolo11n.pt', 'yolo11s.pt'], 
    default='yolo11n.pt'
)

parser.add_argument('--conf', type=float, default=0.25)

args = parser.parse_args()

if not 0 <= args.conf <= 1:
    parser.error('Confidence must be between 0 and 1.')
    
# Arg Parser End


# Read Dataset

df = pd.read_csv(DATA_INDEX)

if len(df) != 54 or not df['photo_id'].is_unique:
    raise ValueError('Invalid dataset. Expected 54 images with unique photo IDs.')

if args.foto:
    df = df[df['photo_id'] == args.foto.upper()]
    
    if df.empty:
        parser.error('Photo ID not found.')
        
# Read Dataset End



#  Identity

now = datetime.now()

print('=' * 60)

print('NIM              :', NIM)
print('Waktu            :', now.strftime('%d-%m-%Y %H:%M:%S'))
print('Model            :', args.model)
print('Confidence       :', args.conf)
print('Total Foto       :', len(df))

print('=' * 60)

# Identity End



# Make Output Folder

run_id = now.strftime('%Y%m%d_%H%M%S_%f')

OUTPUT = ROOT / 'outputs' / 'detection' / run_id
PHOTO_DIR = OUTPUT / 'foto'
RESULT_DIR = OUTPUT / 'hasil'

PHOTO_DIR.mkdir(parents=True)
RESULT_DIR.mkdir(parents=True)

# Make Output Folder End




#  Load Model

model = YOLO(args.model)

records = []
sources = []

# Load Model End



#  Proses Detect

for row in df.itertuples():
    
    image_path = ROOT / row.filepath
    
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    
    result = model.predict(
        source = str(image_path),
        conf = args.conf,
        imgsz = IMG_SIZE,
        device = DEVICE,
        verbose = False
    )[0]
    
    result.save(
        filename = str(RESULT_DIR / row.filename)
    )
    
    shutil.copy2(
        image_path,
        PHOTO_DIR / row.filename
    )
    
    sources.append(
        f'{row.source_id} {row.filename} sendiri'
    )
    
    detections = {
        'cake' : [],
        'donut' : []
    }
    
    for box in result.boxes:
        
        class_id = int(box.cls.item())
        class_name = result.names[class_id]
        confidence = float(box.conf.item())
        
        if class_name not in detections:
            detections[class_name] = []
            
        detections[class_name].append(confidence)
        
    print(f'\n{row.photo_id} | {row.filename} | {row.source_id}')
    
    for class_name, scores in detections.items():
        
        count = len(scores)
        
        if count > 0:
            avg_confidence = sum(scores) / count
            print(
                f' {class_name} : {count} '
                f'({avg_confidence:.4f})'
            )
        else:
            avg_confidence = None
            print(f' {class_name}: 0')
            
        records.append({
            'photo_id': row.photo_id,
            'source_id': row.source_id,
            'filename': row.filename,
            'session': row.session,
            'food_name': row.food_name,
            'presentation': row.presentation,
            'angle': row.angle,
            'class_name': class_name,
            'count': count,
            'mean_confidence': avg_confidence
        })
        
# Proses Detect End


# Export Results

df_results = pd.DataFrame(records)

df_results.to_csv(
    OUTPUT / 'detection_results.csv',
    index = False,
    encoding = 'utf-8-sig'
)

with open(
    OUTPUT / 'sumber_foto.txt',
    'w',
    encoding='utf-8'
) as file:
    file.write('\n'.join(sources) + '\n')
    
target_results = df_results[df_results['class_name'].isin(['cake', 'donut'])]

print('\n' + '=' * 60)
print('DETECTION COMPLETED')
print('\n' + '=' * 60)

print('Total images     :', len(df))
print('Total detections :', df_results['count'].sum())
print('Target detections:', target_results['count'].sum())
print('Output directory :', OUTPUT)

# Export Results End