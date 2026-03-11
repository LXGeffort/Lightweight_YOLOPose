import os

from PIL import Image
import numpy as np
from PIL.Image import Image
from flask import Flask, render_template, Response, request, redirect, url_for
import cv2
import torch
from d_API import ce


class VideoCamera(object):
    def __init__(self, source):
        # Using OpenCV to capture from device 0. If you have trouble capturing
        # from a webcam, comment the line below out and use a video file
        # instead.
        print('source:'+source)
        self.video = cv2.VideoCapture(source)
        # If you decide to use video.mp4, you must have this file in the folder
        # as the main.py.
        # self.video = cv2.VideoCapture('video.mp4')

    def __del__(self):
        self.video.release()

    def get_frame(self):
        success, image = self.video.read()
        # We are using Motion JPEG, but OpenCV defaults to capture raw images,
        # so we must encode it into JPEG in order to correctly display the
        # video stream.
        # ret, jpeg = cv2.imencode('.jpg', image)
        path = "./path/1.jpg"
        cv2.imwrite(path, image)
        ce(path)
        cap = cv2.VideoCapture('./path/2.jpg')
        success, image = cap.read()
        ret, jpeg = cv2.imencode('.jpg', image)
        return jpeg.tobytes()


app = Flask(__name__)
UPLOAD_FOLDER = os.path.join(os.getcwd(), 'path')
if not os.path.exists(UPLOAD_FOLDER):
    os.mkdir(UPLOAD_FOLDER)
os.chmod(UPLOAD_FOLDER, 0o777)

s = 'rtsp://'


@app.route('/camera_message.html', methods=['GET', 'POST'])
def camera_message():
    if request.method == 'GET':
        return render_template('camera_message.html')
    elif request.method == 'POST':
        ip = request.form.get('IP')
        name = request.form.get('name')
        password = request.form.get('password')
        global s
        if name is not None and password is not None:
            s = s+str(name)+':'+str(password)+'@'+ip+'/Streaming/Channels/2'
    return render_template('camera_video.html')


def gen(camera):
    while True:
        frame = camera.get_frame()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')


@app.route('/', methods=['GET', 'POST'])
def home():
    return render_template('index.html')

# 'rtsp://admin:HikRASCUR@192.168.0.6:554/Streaming/Channels/2'
@app.route('/camera_video.html/video_feed', methods=['GET', 'POST'])
def video_feed():
    global s
    print(s)
    return Response(gen(VideoCamera('rtsp://admin:HikRASCUR@192.168.0.6:554/Streaming/Channels/2')),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/camera_video.html', methods=['GET', 'POST'])
def camera_video():
    return render_template('camera_video.html')

@app.route('/img_result.html', methods=['GET', 'POST'])
def a1():
    return render_template('/img_result.html')


@app.route('/img_result.html/img_feed', methods=['GET', 'POST'])
def img_feed():
    cap = cv2.VideoCapture('./path/2.jpg')
    success, image = cap.read()
    ret, jpeg = cv2.imencode('.jpg', image)
    return Response(jpeg.tobytes())

@app.route("/index.html",methods=['GET', 'POST'])
def index():
    return render_template("index.html")


@app.route("/picturesANDvideo.html", methods=['GET', 'POST'])
def picturesANDvideo():
    if request.method == "POST":
        file = request.files['image']
        file.save('./path/1.jpg')
        ce('./path/1.jpg')
    return render_template('picturesANDvideo.html')


@app.route("/video.html",methods=['GET', 'POST'])
def video():
    if request.method == "POST":
        sp=request.form.get('sp')

    return render_template('video.html')


if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True)
