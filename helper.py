from ultralytics import YOLO
import time
import streamlit as st
import cv2
from pytube import YouTube
import logging

import settings

from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
import numpy as np
from PIL import Image
import av

# Configure logging for better debugging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_model(model_path):
    """
    Loads a YOLO object detection model from the specified model_path.
    Optimized for inference with GPU acceleration if available.

    Parameters:
        model_path (str): The path to the YOLO model file.

    Returns:
        A YOLO object detection model.
    """
    try:
        model = YOLO(model_path)
        # Set model to evaluation mode for inference
        model.fuse()  # Fuse Conv2d + BatchNorm2d layers for faster inference
        logger.info(f"Model loaded successfully from {model_path}")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise


def display_tracker_options():
    display_tracker = st.radio("Display Tracker", ('Yes', 'No'))
    is_display_tracker = True if display_tracker == 'Yes' else False
    if is_display_tracker:
        tracker_type = st.radio("Tracker", ("bytetrack.yaml", "botsort.yaml"))
        return is_display_tracker, tracker_type
    return is_display_tracker, None


def _display_detected_frames(conf, model, st_frame, image, is_display_tracking=None, tracker=None):
    """
    Display the detected objects on a video frame using the YOLOv8 model.
    Optimized for better performance and accuracy.

    Args:
    - conf (float): Confidence threshold for object detection.
    - model (YoloV8): A YOLOv8 object detection model.
    - st_frame (Streamlit object): A Streamlit object to display the detected video.
    - image (numpy array): A numpy array representing the video frame.
    - is_display_tracking (bool): A flag indicating whether to display object tracking (default=None).

    Returns:
    None
    """
    # Calculate target dimensions maintaining aspect ratio
    height, width = image.shape[:2]
    target_width = 720
    aspect_ratio = height / width
    target_height = int(target_width * aspect_ratio)
    
    # Resize the image maintaining aspect ratio
    image = cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_LINEAR)

    # Display object tracking, if specified
    if is_display_tracking:
        res = model.track(image, conf=conf, persist=True, tracker=tracker, verbose=False)
    else:
        # Predict the objects in the image using the YOLOv8 model
        res = model.predict(image, conf=conf, verbose=False)

    # Plot the detected objects on the video frame
    res_plotted = res[0].plot()
    st_frame.image(res_plotted,
                   caption='Detected Video',
                   channels="BGR",
                   use_container_width=True
                   )
    
    return res  # Return results for analytics


def play_youtube_video(conf, model):
    """
    Plays a YouTube video. Detects Objects in real-time using the YOLOv8 object detection model.

    Parameters:
        conf: Confidence of YOLOv8 model.
        model: An instance of the `YOLOv8` class containing the YOLOv8 model.

    Returns:
        None
    """
    source_youtube = st.sidebar.text_input("YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...")

    is_display_tracker, tracker = display_tracker_options()

    if st.sidebar.button('Detect Objects', type="primary"):
        if not source_youtube:
            st.sidebar.error("Please enter a YouTube URL")
            return
            
        try:
            with st.spinner("Loading YouTube video..."):
                yt = YouTube(source_youtube)
                # Try to get 720p first, then fallback to lower resolutions
                stream = yt.streams.filter(file_extension="mp4", res="720p").first()
                if stream is None:
                    stream = yt.streams.filter(file_extension="mp4", progressive=True).order_by('resolution').desc().first()
                
                if stream is None:
                    st.error("Could not find a suitable video stream.")
                    return
                    
                vid_cap = cv2.VideoCapture(stream.url)

            st_frame = st.empty()
            frame_count = 0
            
            while vid_cap.isOpened():
                success, image = vid_cap.read()
                if success:
                    frame_count += 1
                    # Process every 2nd frame for better performance
                    if frame_count % 2 == 0:
                        _display_detected_frames(conf,
                                                 model,
                                                 st_frame,
                                                 image,
                                                 is_display_tracker,
                                                 tracker,
                                                 )
                else:
                    vid_cap.release()
                    break
                    
        except Exception as e:
            st.sidebar.error(f"Error loading video: {str(e)}")
            logger.error(f"YouTube video error: {e}")


def play_rtsp_stream(conf, model):
    """
    Plays an rtsp stream. Detects Objects in real-time using the YOLOv8 object detection model.

    Parameters:
        conf: Confidence of YOLOv8 model.
        model: An instance of the `YOLOv8` class containing the YOLOv8 model.

    Returns:
        None

    Raises:
        None
    """
    source_rtsp = st.sidebar.text_input("rtsp stream url:")
    st.sidebar.caption('Example URL: rtsp://admin:12345@192.168.1.210:554/Streaming/Channels/101')
    is_display_tracker, tracker = display_tracker_options()
    if st.sidebar.button('Detect Objects'):
        try:
            vid_cap = cv2.VideoCapture(source_rtsp)
            st_frame = st.empty()
            while (vid_cap.isOpened()):
                success, image = vid_cap.read()
                if success:
                    _display_detected_frames(conf,
                                             model,
                                             st_frame,
                                             image,
                                             is_display_tracker,
                                             tracker
                                             )
                else:
                    vid_cap.release()
                    # vid_cap = cv2.VideoCapture(source_rtsp)
                    # time.sleep(0.1)
                    # continue
                    break
        except Exception as e:
            vid_cap.release()
            st.sidebar.error("Error loading RTSP stream: " + str(e))


def play_webcam(conf, model):
    """
    Plays a webcam stream. Detects Objects in real-time using the YOLOv8 object detection model.

    Parameters:
        conf: Confidence of YOLOv8 model.
        model: An instance of the `YOLOv8` class containing the YOLOv8 model.

    Returns:
        None

    Raises:
        None
    """
    source_webcam = settings.WEBCAM_PATH
    is_display_tracker, tracker = display_tracker_options()
    if st.sidebar.button('Detect Objects'):
        try:
            vid_cap = cv2.VideoCapture(source_webcam)
            st_frame = st.empty()
            while (vid_cap.isOpened()):
                success, image = vid_cap.read()
                if success:
                    _display_detected_frames(conf,
                                             model,
                                             st_frame,
                                             image,
                                             is_display_tracker,
                                             tracker,
                                             )
                else:
                    vid_cap.release()
                    break
        except Exception as e:
            st.sidebar.error("Error loading video: " + str(e))


def play_stored_video(conf, model):
    """
    Plays a stored video file. Tracks and detects objects in real-time using the YOLOv8 object detection model.

    Parameters:
        conf: Confidence of YOLOv8 model.
        model: An instance of the `YOLOv8` class containing the YOLOv8 model.

    Returns:
        None

    Raises:
        None
    """
    source_vid = st.sidebar.selectbox(
        "Choose a video...", settings.VIDEOS_DICT.keys())

    is_display_tracker, tracker = display_tracker_options()

    with open(settings.VIDEOS_DICT.get(source_vid), 'rb') as video_file:
        video_bytes = video_file.read()
    if video_bytes:
        st.video(video_bytes)

    if st.sidebar.button('Detect Video Objects'):
        try:
            vid_cap = cv2.VideoCapture(
                str(settings.VIDEOS_DICT.get(source_vid)))
            st_frame = st.empty()
            while (vid_cap.isOpened()):
                success, image = vid_cap.read()
                if success:
                    _display_detected_frames(conf,
                                             model,
                                             st_frame,
                                             image,
                                             is_display_tracker,
                                             tracker
                                             )
                else:
                    vid_cap.release()
                    break
        except Exception as e:
            st.sidebar.error("Error loading video: " + str(e))



def device_camera(conf, model):
    """
    Plays any local device webcam stream. Detects Objects in real-time using the YOLO object detection model.

    Parameters:
    conf: Confidence of YOLOv8 model.
    model: An instance of the `YOLOv8` class containing the YOLOv8 model.
    
    Returns:
        None

    Raises:
        None
    """
    st.sidebar.title("Device camara Object Detection")
    # model = YOLO("weights/best.pt")

    def video_frame_callback(frame):
        image = frame.to_ndarray(format="bgr24")

        # flipped = image[::-1,:,:]
        # Resize the image while maintaining the aspect ratio
        input = np.asarray(Image.fromarray(image))
        result = model.predict(input, conf=conf)
        res_plotted = result[0].plot()
        # return res_plotted
        # result = model.predict(frame, stream=True, show=True)

        return av.VideoFrame.from_ndarray(res_plotted, format="bgr24")


    webrtc_streamer(key="example", 
                    video_frame_callback=video_frame_callback,
                    media_stream_constraints={"video": True, "audio": False},
                    rtc_configuration={
                        "iceServers": [
                            {
                                "urls": ["stun:stun.l.google.com:19302"]
                             }]}
                    )

    # webrtc_streamer(
    #     key="example",
    #     # video_transformer_factory=lambda: MyVideoTransformer(conf, model),
    #     # rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    #     media_stream_constraints={"video": True, "audio": False},
    # )

