from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import imageio_ffmpeg

from ultralytics import YOLO

st.set_page_config(
    page_title='Wadai Detection',
    page_icon='🔍',
    layout='wide'
)

IMAGE_SIZE = 640
DEVICE = 'cpu'

TARGET_CLASSES = [54, 55]

@st.cache_resource
def load_model(model_name):
    return YOLO(model_name)

def predict(model, image, confidence, target_only):

    classes = TARGET_CLASSES if target_only else None

    result = model.predict(
        source=image,
        conf=confidence,
        imgsz=IMAGE_SIZE,
        device=DEVICE,
        classes=classes,
        verbose=False
    )[0]

    return result


def get_detections(result):

    records = []

    for box in result.boxes:

        class_id = int(box.cls.item())

        records.append({
            'class_name': result.names[class_id],
            'confidence': float(box.conf.item())
        })

    return pd.DataFrame(
        records,
        columns=['class_name', 'confidence']
    )
    
st.sidebar.title('Settings')

mode = st.sidebar.radio(
    'Input type',
    ['Image', 'Video']
)

model_name = st.sidebar.selectbox(
    'Model',
    ['yolo11n.pt', 'yolo11s.pt']
)

confidence = st.sidebar.slider(
    'Confidence threshold',
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

target_only = st.sidebar.checkbox(
    'Target classes only',
    value=False
)

st.sidebar.divider()

st.sidebar.caption('Device: CPU')
st.sidebar.caption('Image size: 640 px')
st.sidebar.caption('Target classes: cake, donut')

st.title('Wadai Detection')
st.write('Computer Vision · Studi Kasus 20')


def image_detection():

    st.subheader('Image Detection')

    uploaded = st.file_uploader(
        'Upload an image',
        type=['jpg', 'jpeg', 'png', 'webp']
    )

    if uploaded is None:
        return

    image = cv2.imdecode(
        np.frombuffer(uploaded.getvalue(), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        st.error('Unable to read image.')
        return

    run = st.button(
        'Run Detection',
        type='primary',
        width='content'
    )

    left, right = st.columns(2)

    with left:

        st.markdown('**Original Image**')
        st.image(image, channels='BGR')

    if not run:
        return

    model = load_model(model_name)

    with st.spinner('Detecting objects...'):

        result = predict(
            model,
            image,
            confidence,
            target_only
        )

        annotated = result.plot()

        df = get_detections(result)

    with right:

        st.markdown('**Detection Result**')
        st.image(annotated, channels='BGR')

    st.divider()

    st.subheader('Detection Summary')

    cake_count = (df['class_name'] == 'cake').sum()
    donut_count = (df['class_name'] == 'donut').sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric('Total Objects', len(df))
    col2.metric('Cake', cake_count)
    col3.metric('Donut', donut_count)

    col4.metric(
        'Inference',
        f"{result.speed['inference']:.2f} ms"
    )

    st.dataframe(
        df.round(4),
        hide_index=True,
        width='stretch'
    )

    if df.empty:
        st.info('No objects detected.')

    _, encoded = cv2.imencode('.png', annotated)

    col1, col2 = st.columns(2)

    col1.download_button(
        'Download Image',
        data=encoded.tobytes(),
        file_name='detection.png',
        mime='image/png',
        on_click='ignore'
    )

    col2.download_button(
        'Download CSV',
        data=df.to_csv(index=False),
        file_name='detection.csv',
        mime='text/csv',
        on_click='ignore'
    )
    
def process_video(model, input_path, output_path):

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise ValueError('Unable to open video.')

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        cap.release()
        raise ValueError('Invalid video FPS.')

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError('Unable to create output video.')

    progress = st.progress(0)

    records = []
    frame_id = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            result = predict(
                model,
                frame,
                confidence,
                target_only
            )

            writer.write(result.plot())

            labels = [
                result.names[int(box.cls.item())]
                for box in result.boxes
            ]

            records.append({
                'frame_id': frame_id,
                'time_sec': frame_id / fps,
                'cake_count': labels.count('cake'),
                'donut_count': labels.count('donut'),
                'total_objects': len(labels),
                'inference_ms': result.speed['inference']
            })

            frame_id += 1

            if total_frames > 0 and frame_id % 10 == 0:
                progress.progress(
                    min(frame_id / total_frames, 1.0)
                )

    finally:

        cap.release()
        writer.release()

    progress.progress(1.0)

    if not records:
        raise ValueError('No readable frames.')

    return pd.DataFrame(records)

def convert_video(input_path, output_path):

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    subprocess.run(
        [
            ffmpeg,
            '-y',
            '-i', str(input_path),
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
            '-an',
            str(output_path)
        ],
        check=True,
        capture_output=True
    )
    
def video_detection():

    st.subheader('Video Detection')

    uploaded = st.file_uploader(
        'Upload a video',
        type=['mp4']
    )

    if uploaded is None:
        return

    run = st.button(
        'Run Detection',
        type='primary',
        width='content'
    )

    left, right = st.columns(2)

    with left:

        st.markdown('**Original Video**')
        st.video(uploaded.getvalue())

    if not run:
        return

    model = load_model(model_name)

    with TemporaryDirectory() as temp:

        temp = Path(temp)

        input_path = temp / 'input.mp4'
        output_path = temp / 'output.mp4'
        final_path = temp / 'result.mp4'

        input_path.write_bytes(uploaded.getvalue())

        df = process_video(
            model,
            input_path,
            output_path
        )

        with st.spinner('Preparing video playback...'):
            convert_video(output_path, final_path)

        video_bytes = final_path.read_bytes()

    with right:

        st.markdown('**Detection Result**')
        st.video(video_bytes)

    df['target_count'] = (
        df['cake_count'] + df['donut_count']
    )

    detection_rate = (
        (df['target_count'] > 0).mean() * 100
    )

    st.divider()

    st.subheader('Video Summary')

    col1, col2, col3, col4 = st.columns(4)

    col1.metric('Total Frames', len(df))

    col2.metric(
        'Detection Rate',
        f'{detection_rate:.2f}%'
    )

    col3.metric(
        'Max Target Count',
        df['target_count'].max()
    )

    col4.metric(
        'Avg. Inference',
        f"{df['inference_ms'].mean():.2f} ms"
    )

    st.caption(
        'Detection rate represents the percentage of '
        'frames containing at least one target detection.'
    )

    st.line_chart(
        df,
        x='time_sec',
        y=['cake_count', 'donut_count']
    )

    st.dataframe(
        df.round(3),
        hide_index=True,
        width='stretch'
    )

    col1, col2 = st.columns(2)

    col1.download_button(
        'Download Video',
        data=video_bytes,
        file_name='video_detection.mp4',
        mime='video/mp4',
        on_click='ignore'
    )

    col2.download_button(
        'Download CSV',
        data=df.to_csv(index=False),
        file_name='frame_results.csv',
        mime='text/csv',
        on_click='ignore'
    )
    
if mode == 'Image':
    image_detection()
else:
    video_detection()