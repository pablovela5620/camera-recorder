# import the necessary packages
from threading import Thread

import cv2


class WebcamVideoStream:
    def __init__(self, src=0, name="WebcamVideoStream") -> None:
        # initialize the video camera stream and read the first frame
        # from the stream
        self.stream = cv2.VideoCapture(src)
        (self.grabbed, self.frame) = self.stream.read()
        # self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        # self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        # self.stream.set(cv2.CAP_PROP_FPS, 30)

        # initialize the thread name
        self.name: str = name

        # initialize the variable used to indicate if the thread should
        # be stopped
        self.stopped: bool = False

    def start(self):
        # start the thread to read frames from the video stream
        t = Thread(target=self.update, name=self.name, args=())
        t.daemon = True
        t.start()
        return self

    def update(self):
        # keep looping infinitely until the thread is stopped
        while True:
            # if the thread indicator variable is set, stop the thread
            if self.stopped:
                return

            # otherwise, read the next frame from the stream
            (self.grabbed, self.frame) = self.stream.read()

    def read(self):
        # return the frame most recently read
        return self.frame

    def stop(self):
        # indicate that the thread should be stopped
        self.stopped = True
