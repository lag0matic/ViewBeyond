"""Baballonia-compatible OSC and the imported optional built-in VRChat bridge."""
import math,queue,socket,struct,subprocess,sys,threading,time
from pathlib import Path
from .common import ROOT
from .face_profile import FACE_NAMES


APP_DIRECTORY = Path(sys.executable).parent if getattr(sys,'frozen',False) else ROOT
BUNDLED_BRIDGE = APP_DIRECTORY/'bridge/windows-x64/ViewBeyond.Bridge.exe'
if not BUNDLED_BRIDGE.is_file():
    BUNDLED_BRIDGE = ROOT/'bridge/windows-x64/ViewBeyond.Bridge.exe'


def osc_message(address,value):
    if not address.startswith('/') or '\0' in address or not math.isfinite(value):raise ValueError('Invalid OSC expression')
    def string(value):
        data=value.encode('utf-8')+b'\0';return data+b'\0'*((-len(data))%4)
    return string(address)+string(',f')+struct.pack('>f',value)

def direct_gaze_header(prefix):
    address = (prefix + '/viewbeyond/directGaze').encode('utf-8') + b'\0'
    return address + bytes(-len(address) % 4) + b',ffff\0\0\0'


def direct_gaze_message(header, packet):
    if not packet.get('gaze_fresh'):
        return None
    eyes = packet['avatar']['eyes']
    angles = [eyes[side][key] for side in ('left', 'right') for key in ('pitch_deg', 'yaw_deg')]
    if any(v is None or not math.isfinite(v) for v in angles):
        return None
    # ViewBeyond pitch is positive up. VRChat pitch is positive down.
    lp, ly, rp, ry = angles
    return header + struct.pack('>4f', -lp, ly, -rp, ry)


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
    if 'measured_pupil' in avatar:
        pupil=avatar['measured_pupil']
    else:
        pupil=sum(avatar['eyes'][e]['pupil'] for e in ['left','right'])/2
    if pupil is not None:result['viewbeyond/eyePupil']=pupil
    return result


def neutral_expressions(kind):
    if kind == 'face':
        return dict.fromkeys(FACE_NAMES, 0.)
    values = {'viewbeyond/eyePupil':.5}
    for eye in ('left','right'):
        for channel in ('X','Y','Squint','Brow','BrowRaise'):
            values[eye+'Eye'+channel] = 0.
        values[eye+'EyeLid'] = 1.
        values['viewbeyond/'+eye+'EyeWide'] = 0.
    return values


class OscOutput:
    def __init__(self,settings,get_eye,get_face,integrated=True,profile_folder=ROOT/'data/face/profile',babble_module=False):
        self.settings=settings;self.get_eye=get_eye;self.get_face=get_face;self.integrated=integrated
        self.profile_folder=profile_folder
        self.babble_module=babble_module
        self.direct_gaze=settings.get('direct_gaze', False)
        self.stop_event=threading.Event();self.error=None;self.state='Stopped';self.process=None;self.bridge_status=''
        self.reader=None
        self.avatar_mode='Waiting for avatar'
        self.stats={'messages':0,'eye_frames':0,'face_frames':0};self.thread=threading.Thread(target=self.run,daemon=True)

    def start(self):self.thread.start()

    @property
    def headline(self):
        if self.state in ('Stopped','Starting output'):
            return 'Output starting'
        return self.avatar_mode if self.integrated else 'Sending Babble OSC'

    def observe_bridge_line(self,line):
        # These transitions come from the same service that switches the send path.
        # Ignore incidental logs and any user-controlled avatar name earlier in a line.
        _, marker, message=line.partition('IntegratedVrcftOutputService[0] ')
        if not marker:
            return
        if message=='Avatar output mode: native full-face v1':
            self.avatar_mode='Native face tracking'
        elif message=='Avatar output mode: legacy/Unified parameters':
            self.avatar_mode='Legacy VRCFT'
        elif message.startswith(('Live VRChat avatar unavailable;', 'Built-in VRCFT enabled;', 'Built-in VRCFT disabled;')):
            self.avatar_mode='Waiting for avatar'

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
                            self.observe_bridge_line(line.strip())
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
            gaze_header=direct_gaze_header(prefix)
            previous={'eye':None,'face':None}
            release_attempts={'eye':0,'face':0}
            self.state='Built-in bridge active' if self.integrated else 'Babble OSC active'
            while not self.stop_event.wait(.003):
                if messages:
                    for _ in range(messages.maxsize):
                        try:self.bridge_status=messages.get_nowait()
                        except queue.Empty:break
                if self.process and self.process.poll() is not None:raise RuntimeError('VRChat bridge exited')
                for kind,getter in [('eye',self.get_eye),('face',self.get_face)]:
                    packet=getter()
                    now=time.perf_counter()
                    if packet and packet.get('active',True) and now-packet['timestamp']<=.25:
                        if packet['timestamp']==previous[kind]:continue
                        previous[kind]=packet['timestamp']
                        release_attempts[kind]=0
                        values=eye_expressions(packet) if kind=='eye' else packet['output']
                        self.stats[kind+'_frames']+=1
                        if kind=='eye' and self.integrated and self.direct_gaze and self.avatar_mode=='Native face tracking':
                            gaze=direct_gaze_message(gaze_header,packet)
                            if gaze is not None:
                                sock.sendto(gaze,destination)
                                self.stats['messages']+=1
                    else:
                        # Release only a feed we drove. Repeat briefly for UDP loss,
                        # then let the bridge's activity flag expire.
                        last=previous[kind]
                        attempt=release_attempts[kind]
                        if last is None or attempt>=3 or now-last<.25+.10*attempt:continue
                        values=neutral_expressions(kind)
                        release_attempts[kind]+=1
                    if kind=='eye' and self.babble_module:
                        aliases={}
                        for eye in ('left','right'):
                            for channel in ('X','Y','Lid'):
                                key=eye+'Eye'+channel
                                if key in values:aliases[key[0].upper()+key[1:]]=values[key]
                            aliases[eye.title()+'EyeWiden']=values['viewbeyond/'+eye+'EyeWide']
                        values=aliases
                    for name,value in values.items():sock.sendto(osc_message(prefix+'/'+name,value),destination);self.stats['messages']+=1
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
