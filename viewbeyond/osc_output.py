"""Baballonia-compatible OSC and the imported optional built-in VRChat bridge."""
import math,queue,socket,struct,subprocess,threading,time
from .common import ROOT


BUNDLED_BRIDGE = ROOT/'bridge/windows-x64/ViewBeyond.Bridge.exe'


def osc_message(address,value):
    if not address.startswith('/') or '\0' in address or not math.isfinite(value):raise ValueError('Invalid OSC expression')
    def string(value):
        data=value.encode('utf-8')+b'\0';return data+b'\0'*((-len(data))%4)
    return string(address)+string(',f')+struct.pack('>f',value)


def eye_expressions(packet):
    avatar=packet['avatar'];result={}
    for j,eye in enumerate(['left','right']):
        e=avatar['eyes'][eye]
        if e['yaw_deg'] is not None and e['pitch_deg'] is not None:
            # VRCFT's Vector2.ToYaw/ToPitch take atan of these tangent coordinates.
            result[eye+'EyeX']=float(max(-1,min(1,math.tan(math.radians(e['yaw_deg'])))))
            result[eye+'EyeY']=float(max(-1,min(1,math.tan(math.radians(e['pitch_deg'])))))
        # Lid/expression measurements remain usable without a gaze estimate.
        # Suppressing the whole eye can leave the avatar's previous blink stuck.
        result[eye+'EyeLid']=e['opening'];result[eye+'EyeSquint']=float(e.get('squint',packet['squint'][j]))
        result[eye+'EyeBrow']=avatar.get('brow_lower') or 0.
        result[eye+'EyeBrowRaise']=avatar.get('brow_raise') or 0.
        result['viewbeyond/'+eye+'EyeWide']=float(e.get('wide',0.))
    if result:result['viewbeyond/eyePupil']=sum(avatar['eyes'][e]['pupil'] for e in ['left','right'])/2
    return result


class OscOutput:
    def __init__(self,settings,get_eye,get_face,integrated=True,profile_folder=ROOT/'data/face/profile',babble_module=False):
        self.settings=settings;self.get_eye=get_eye;self.get_face=get_face;self.integrated=integrated
        self.profile_folder=profile_folder
        self.babble_module=babble_module
        self.stop_event=threading.Event();self.error=None;self.state='Stopped';self.process=None;self.bridge_status=''
        self.reader=None
        self.stats={'messages':0,'eye_frames':0,'face_frames':0};self.thread=threading.Thread(target=self.run,daemon=True)

    def start(self):self.thread.start()

    def run(self):
        sock=None;messages=None
        try:
            self.state='Starting output'
            if self.integrated:
                if BUNDLED_BRIDGE.is_file():
                    command=[str(BUNDLED_BRIDGE)]
                else:
                    bridge=ROOT/'bridge/bin/Release/net10.0/ViewBeyond.Bridge.dll'
                    if not bridge.is_file():raise RuntimeError('The built-in VRChat bridge is missing.')
                    command=['dotnet',str(bridge)]
                self.process=subprocess.Popen([*command,'--profile',str(self.profile_folder)],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                    text=True,errors='replace',creationflags=subprocess.CREATE_NO_WINDOW)
                messages=queue.Queue(maxsize=100)
                def read():
                    with stdout:
                        for line in stdout:
                            try:messages.put_nowait(line.rstrip())
                            except queue.Full:
                                try:messages.get_nowait()
                                except queue.Empty:pass
                                messages.put_nowait(line.rstrip())
                stdout=self.process.stdout
                self.reader=threading.Thread(target=read,daemon=True,name='viewbeyond-bridge-log')
                self.reader.start();deadline=time.perf_counter()+8;ready=False;last=''
                while time.perf_counter()<deadline and not self.stop_event.is_set():
                    try:
                        last=messages.get(timeout=.1)
                        if last=='BRIDGE_READY':ready=True;break
                    except queue.Empty:pass
                    if self.process.poll() is not None:raise RuntimeError('Bridge could not start: '+last)
                if self.stop_event.is_set():return
                if not ready:raise RuntimeError('Bridge did not become ready; close other Baballonia/VRCFT copies before enabling it')
            sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
            destination=(self.settings['address'],int(self.settings['port']));prefix=self.settings['prefix']
            previous={'eye':None,'face':None};self.state='Built-in bridge active' if self.integrated else 'Babble OSC active'
            while not self.stop_event.wait(.003):
                if messages:
                    for _ in range(messages.maxsize):
                        try:self.bridge_status=messages.get_nowait()
                        except queue.Empty:break
                if self.process and self.process.poll() is not None:raise RuntimeError('VRChat bridge exited')
                for kind,getter in [('eye',self.get_eye),('face',self.get_face)]:
                    packet=getter()
                    if not packet or packet['timestamp']==previous[kind] or time.perf_counter()-packet['timestamp']>.25:continue
                    previous[kind]=packet['timestamp']
                    if kind=='eye' and not packet.get('active',True):continue
                    values=eye_expressions(packet) if kind=='eye' else packet['output']
                    if kind=='eye' and self.babble_module:
                        aliases={}
                        for eye in ('left','right'):
                            for channel in ('X','Y','Lid'):
                                key=eye+'Eye'+channel
                                if key in values:aliases[key[0].upper()+key[1:]]=values[key]
                            aliases[eye.title()+'EyeWiden']=values['viewbeyond/'+eye+'EyeWide']
                        values=aliases
                    for name,value in values.items():sock.sendto(osc_message(prefix+'/'+name,value),destination);self.stats['messages']+=1
                    self.stats[kind+'_frames']+=1
        except Exception as error:self.error=str(error);self.state='Output error'
        finally:
            try:
                if sock is not None:sock.close()
            finally:
                if self.process is not None:self.stop_bridge()
            if not self.error:self.state='Stopped'

    def stop_bridge(self):
        process=self.process
        try:
            if process.poll() is None:
                try:
                    process.stdin.write('STOP\n')
                    process.stdin.flush()
                    process.wait(timeout=6)
                except (OSError,ValueError,subprocess.TimeoutExpired):
                    process.kill()
                    process.wait(timeout=2)
        except (OSError,subprocess.TimeoutExpired) as error:
            self.error=self.error or f'Could not stop the VRChat bridge: {error}'
            self.state='Output error'
        finally:
            try:
                process.stdin.close()
            except OSError:
                pass
            if self.reader is not None and self.reader.ident is not None:
                self.reader.join(timeout=.5)
            else:
                process.stdout.close()
            if process.poll() is not None:
                self.process=None

    def stop(self):
        self.stop_event.set()
        if self.thread.ident is not None:self.thread.join(timeout=10)
        if self.thread.is_alive():raise RuntimeError('Output worker did not stop')
        if self.process is not None:
            # A failed kill leaves ownership with this output so the next Stop can retry.
            self.stop_bridge()
            if self.process is not None:raise RuntimeError('VRChat bridge did not stop')
