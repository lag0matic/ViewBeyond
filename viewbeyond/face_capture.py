"""Bounded latest-frame face capture; COM cameras use the existing Babble JPEG framing."""
from __future__ import annotations
import struct,sys,threading,time
import cv2,numpy as np
from .common import ROOT
from .face_profile import FaceRunner


def face_serial_ports():
    if (ROOT/'vendor'/'serial').is_dir() and str(ROOT/'vendor') not in sys.path:
        sys.path.insert(0,str(ROOT/'vendor'))
    from serial.tools import list_ports
    return sorted(port.device for port in list_ports.comports())


class BabbleJpegParser:
    def __init__(self):self.buffer=bytearray()

    def feed(self,data):
        self.buffer.extend(data);frames=[]
        while True:
            index=self.buffer.find(b'\xff\xa0\xff\xa1')
            if index<0:
                self.buffer[:]=self.buffer[-3:];break
            if index:del self.buffer[:index]
            if len(self.buffer)<8:break
            size=struct.unpack_from('<H',self.buffer,4)[0]
            if self.buffer[6:8]!=b'\xff\xd8' or size<4:
                del self.buffer[0];continue
            total=size+6
            if len(self.buffer)<total:break
            jpeg=bytes(self.buffer[6:total]);del self.buffer[:total]
            if jpeg.endswith(b'\xff\xd9'):frames.append(jpeg)
        return frames


class FaceCapture:
    def __init__(self,profile,profile_folder=ROOT/'data/face/profile'):
        self.profile=profile;self.stop_event=threading.Event();self.lock=threading.Lock()
        self.profile_folder=profile_folder
        self.slot=None;self.latest=None;self.error=None;self.device=None;self.stalled=False
        self.stats={'read':0,'processed':0,'skipped':0,'released':True}
        self.threads=[threading.Thread(target=f,daemon=True) for f in [self.read,self.process]]

    def start_preview(self):
        self.threads[0].start()

    def start(self):
        try:
            if self.threads[0].ident is None:
                self.start_preview()
            else:
                with self.lock:
                    self.slot = None
                    self.stats['read'] = 0
            self.threads[1].start()
        except RuntimeError:
            self.stop_event.set()
            raise

    def publish(self,image):
        with self.lock:
            self.stalled=False
            self.stats['read']+=1;self.slot=(self.stats['read'],time.perf_counter(),image)

    def read(self):
        try:
            address=self.profile['camera_address']
            if address.upper().startswith('COM'):
                vendor = str(ROOT/'vendor')
                if vendor not in sys.path:
                    sys.path.insert(0,vendor)
                import serial
                self.device=serial.Serial(port=None,baudrate=3000000,timeout=.1,write_timeout=.1)
                # Match System.IO.Ports defaults; asserting DTR/RTS can reset boards.
                self.device.dtr=False;self.device.rts=False;self.device.port=address;self.device.open()
                self.stats['released']=False;parser=BabbleJpegParser()
                last_frame=time.perf_counter()
                while not self.stop_event.is_set():
                    data=self.device.read(max(1,min(65536,self.device.in_waiting)))
                    encoded=parser.feed(data)
                    if encoded:
                        image=cv2.imdecode(np.frombuffer(encoded[-1],np.uint8),cv2.IMREAD_GRAYSCALE)
                        if image is not None:
                            self.publish(image)
                            last_frame=time.perf_counter()
                            continue
                    if not self.stalled and time.perf_counter()-last_frame >= 1.:
                        with self.lock:
                            self.stalled=True
                            self.slot=self.latest=None
            else:
                source=int(address) if address.isdigit() else address
                self.device=cv2.VideoCapture(source,cv2.CAP_DSHOW if isinstance(source,int) else cv2.CAP_ANY)
                if not self.device.isOpened():raise RuntimeError('Face camera could not be opened')
                self.stats['released']=False;failures=0
                while not self.stop_event.is_set():
                    ok,image=self.device.read()
                    if ok:failures=0;self.publish(image)
                    else:
                        failures+=1
                        if failures>=10:raise RuntimeError('Face camera stopped delivering frames')
        except Exception as error:
            self.error=str(error);self.stop_event.set()
        finally:
            try:
                if self.device is not None:
                    if hasattr(self.device,'release'):self.device.release()
                    else:self.device.close()
                self.stats['released']=True
            except Exception as error:
                self.error = self.error or f'Could not release face camera: {error}'
                self.stop_event.set()
            finally:
                self.device = None

    def process(self):
        try:
            runner = None
            last=0
            while not self.stop_event.is_set():
                with self.lock:slot=self.slot
                if slot is None or slot[0]==last:self.stop_event.wait(.002);continue
                number,timestamp,image=slot;self.stats['skipped']+=number-last-1;last=number
                profile = self.profile
                if runner is None or runner.profile['model_sha256'] != profile['model_sha256']:
                    runner = FaceRunner(self.profile_folder, profile)
                runner.profile=profile
                result=runner.update(image,timestamp)
                result['source_frame']=image
                with self.lock:
                    if (not self.stalled and profile['model_sha256'] == self.profile['model_sha256']
                            and profile['camera_transform'] == self.profile['camera_transform']):
                        self.latest=result
                    self.stats['processed']+=1
        except Exception as error:self.error=str(error);self.stop_event.set()

    def stop(self):
        self.stop_event.set()
        device = self.device
        if device is not None and hasattr(device,'cancel_read'):
            try:device.cancel_read()
            except Exception:pass
        deadline = time.monotonic() + 5.
        for thread in self.threads:
            if thread.ident is not None:
                thread.join(timeout=max(0., deadline-time.monotonic()))
        if any(t.is_alive() for t in self.threads):
            raise RuntimeError('Mouth tracking did not stop. Try Stop tracking again or restart ViewBeyond.')
        with self.lock:
            self.slot = self.latest = None
