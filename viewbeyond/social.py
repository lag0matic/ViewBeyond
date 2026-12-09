"""Avatar behavior shaping, separate from raw tracking and accuracy metrics."""
import math
from collections import deque
import numpy as np
from .control_filters import ControlFilters


def closure_curve(score):
    """Reduce partial closure while keeping fully open and fully closed endpoints."""
    return float(score)**2


def expressive_lid_opening(opening, strength):
    """Scale partial closure, tapering back to the measured lid for a blink."""
    if strength == 1. or opening <= .05:
        return opening
    closure = 1. - opening
    blend = min(1., max(0., (closure - .45) / .50))
    blend = blend * blend * (3. - 2. * blend)
    return 1. - closure * (strength + (1. - strength) * blend)


class SocialOutputs:
    def __init__(self,gaze_tau=.025,maximum_speed=720.,normal_vergence=1.75,cross_vergence=40.,settings_store=None):
        self.controls=ControlFilters(settings_store)
        self.tau,self.speed=gaze_tau,maximum_speed
        self.normal,self.cross=normal_vergence,cross_vergence
        self.squint_bias=0.;self.squint_since=None
        self.time=None;self.common=None;self.cross_since=None;self.cross_active=False;self.cross_amount=0.
        self.last_vergence_time=None
        self.brow_values={'brow_raise':None,'brow_lower':None}
        self.wink_since={'left':None,'right':None}
        self.lids={e:{'closed':False,'opening':None,'partial_score':None,'partial_since':None,'score':0.,
                      'last_full_closure':None,'blink_until':0.,'wide':0.} for e in ['left','right']}
        self.pupils={e:{'start':None,'reference':None,'samples':[],'recent':deque(maxlen=5),'value':.5,
                        'last_observed':None} for e in ['left','right']}

    def set_squint_fit(self, refs):
        """Use the two validated halfway holds from this wearing only."""
        self.squint_bias=0.
        self.squint_since=None
        if not all(refs.get(e) for e in ('left','right')):return
        l,r=(refs[e]['squint'] for e in ('left','right'))
        if math.isfinite(l) and math.isfinite(r) and abs(l-r)<=.45:
            self.squint_bias=max(-.15,min(.15,l-r))

    def balance_partial_lids(self,eyes,tracking,t,dt):
        # This is an output correction. Never feed it into closure detection,
        # filter histories, wink isolation, or user calibration measurements.
        if not self.squint_bias:return
        l,r=(tracking['eyes'][e]['fully_closed_score'] for e in ('left','right'))
        left,right=eyes['left'],eyes['right']
        active=(all(tracking['eyes'][e].get('continuous_lid') and not self.lids[e]['closed']
                    and (self.lids[e]['last_full_closure'] is None or t-self.lids[e]['last_full_closure']>.2)
                    for e in ('left','right')) and min(l,r)>.14 and max(l,r)<.94
                and abs(l-r)<.45 and min(left['opening'],right['opening'])>.08
                and (l-r)*self.squint_bias>0.)
        if not active or dt>=.1:self.squint_since=None
        if not active:return
        if self.squint_since is None:self.squint_since=t
        weight=min(1.,max(0.,(t-self.squint_since-.16)/.16),
                   (min(l,r)-.14)/.10,(.94-max(l,r))/.09,(.45-abs(l-r))/.15)
        for key,sign in (('opening',-1.),('squint',1.)):
            gap=(left[key]-right[key])*sign
            if gap*self.squint_bias>0:
                shift=math.copysign(min(abs(gap)*.5,abs(self.squint_bias)*.5),gap)*weight*sign
                left[key]-=shift;right[key]+=shift

    def update_convergence(self, measured, timestamp, dt):
        span = self.cross - self.normal
        if measured is not None:
            self.last_vergence_time = timestamp
        elif self.last_vergence_time is not None and timestamp - self.last_vergence_time <= .12:
            self.controls.observed('cross_strength', self.cross_amount)
            return
        # The neutral reference supplies the zero of measured convergence.
        # A small dead zone rejects jitter and negative disparity stays neutral.
        input_amount = 0. if measured is None else float(np.clip((measured - 1.5) / span, 0., 1.))
        desired = self.controls.process('cross_strength', input_amount, timestamp, force_zero=input_amount == 0.)
        response = 1. - math.exp(-dt/.045) if self.controls.baseline('cross_strength') else 1.
        step = dt * 150. / span
        self.cross_amount += float(np.clip((desired - self.cross_amount) * response, -step, step))
        self.controls.observed('cross_strength', self.cross_amount)

    def update(self,tracking,cross_intent=0.,brow_raise=None,brow_lower=None,squint_left=0.,squint_right=0.,wide_left=0.,wide_right=0.,wink_left=0.,wink_right=0.,blink_intent=0.,cross_minimum=0.,cross_qualified=True):
        t=tracking['timestamp']
        if not math.isfinite(t) or (self.time is not None and t<=self.time):raise ValueError('Ordered finite timestamps required')
        dt=0. if self.time is None else min(t-self.time,.1);self.time=t
        self.controls.refresh()
        continuous = 'relative_vergence_deg' in tracking
        closure_scores={}
        for eye in ['left','right']:
            reading=tracking['eyes'][eye]
            # Reopening traverses the same scores as a held squint. Bring the
            # optional middle-range boost back gradually after a full blink.
            last_closed=self.lids[eye]['last_full_closure']
            weight=1. if last_closed is None else min(1.,max(0.,(t-last_closed-.16)/.12))
            closure_scores[eye]=self.controls.process('closure_'+eye,reading.get('lid_closed_score',reading['fully_closed_score']),t,
                                                       midpoint_weight=weight)
        wink_active={}
        for eye,confidence,opposite in [('left',wink_left,wink_right),('right',wink_right,wink_left)]:
            reading=tracking['eyes'][eye]
            closed=closure_scores[eye]
            candidate=confidence>=.85 and opposite<.15 and blink_intent<.15 and closed>=reading.get('lid_close_threshold',.35)
            if candidate:
                if self.wink_since[eye] is None:self.wink_since[eye]=t
            else:self.wink_since[eye]=None
            wink_active[eye]=self.wink_since[eye] is not None and t-self.wink_since[eye]>=.025
        isolation=self.controls.process('wink_isolation',max(wink_left if wink_active['left'] else 0.,wink_right if wink_active['right'] else 0.),t,
                                        force_zero=not any(wink_active.values()))
        estimates=[]
        for eye,sign in [('left',1),('right',-1)]:
            value=tracking['gaze'][eye]
            if value['fresh'] and value['gaze'] is not None:
                point=np.asarray(value['gaze'],float)
                if not continuous:
                    point=point-np.array([sign*self.normal/2,0])
                estimates.append((point,1. if tracking['eyes'][eye]['source']=='geometry' else .35))
        # Crossing is outside the ordinary gaze calibration. Do not let those
        # estimates drag the common gaze sideways while intentional cross is on.
        if continuous and len(estimates) < 2:
            # During a wink the remaining eye cannot disambiguate version and vergence.
            estimates=[]
        if estimates and (continuous or (cross_intent<.75 and not self.cross_active)):
            if not continuous and len(estimates)==2 and np.linalg.norm(estimates[0][0]-estimates[1][0])>8:
                if estimates[0][1]!=estimates[1][1]:target=max(estimates,key=lambda p:p[1])[0]
                elif self.common is not None:target=min(estimates,key=lambda p:np.linalg.norm(p[0]-self.common))[0]
                else:target=np.mean([p[0] for p in estimates],axis=0)
            else:target=np.average([p[0] for p in estimates],axis=0,weights=[p[1] for p in estimates])
            target=np.clip(target,[-30,-24],[30,24])
            names=['gaze_horizontal','gaze_vertical']
            target=np.array([self.controls.process(name,float(target[j]),t) for j,name in enumerate(names)])
            if self.common is None:self.common=target
            else:
                delta=np.array([(target[j]-self.common[j])*(1-math.exp(-dt/max(self.tau,1e-6)) if self.controls.baseline(name) else 1.) for j,name in enumerate(names)])
                length=np.linalg.norm(delta);delta*=min(1.,self.speed*dt/max(length,1e-9));self.common+=delta
            for j,name in enumerate(names):self.controls.observed(name,self.common[j])
        if continuous:
            self.update_convergence(tracking['relative_vergence_deg'], t, dt)
        else:
            qualified=cross_qualified and cross_intent>cross_minimum
            adjusted=self.controls.process('cross_detection',float(np.clip(cross_intent,0,1)),t,force_zero=not qualified)
            intent=float(np.clip(adjusted,0,1)) if qualified else 0.
            if intent>=.75:
                if self.cross_since is None:self.cross_since=t
                if t-self.cross_since>=.12:self.cross_active=True
            elif intent<=.35:self.cross_since=None;self.cross_active=False
            elif not self.cross_active:self.cross_since=None
            desired=self.controls.process('cross_strength',intent if self.cross_active else 0.,t,force_zero=not self.cross_active)
            self.cross_amount+=(desired-self.cross_amount)*(1-math.exp(-dt/.08) if self.controls.baseline('cross_strength') else 1.)
            self.controls.observed('cross_strength',self.cross_amount)
        vergence=self.normal+(self.cross-self.normal)*self.cross_amount
        eyes={}
        measured_pupils=[]
        for eye,sign in [('left',1),('right',-1)]:
            p=self.pupils[eye];reading=tracking['eyes'][eye];major=reading.get('apparent_pupil_major_px')
            continuous_lid=reading.get('continuous_lid',False)
            # Closure confidence is a binary classifier score, not partial lid height.
            lid=self.lids[eye];score=closure_scores[eye]
            close_at=reading.get('lid_close_threshold',.35);reopen_at=reading.get('lid_reopen_threshold',.30)
            force_at=max(.9,close_at)
            squint=float(np.clip(squint_left if eye=='left' else squint_right,0,1))
            if squint>=.75:
                if lid['partial_since'] is None:lid['partial_since']=t
            else:lid['partial_since']=None
            # Close without an extra confirmation delay. Partial-lid evidence
            # should not turn a counter-squint into a full blink.
            partial_cue=squint>=.75
            candidate=score>=close_at and not (partial_cue and score<.75)
            if score>=force_at and lid['score']<force_at:lid['blink_until']=t+.06
            lid['score']=score
            sustained=lid['partial_since'] is not None and t-lid['partial_since']>=.06 and t>=lid['blink_until']
            # A strong partial-lid cue can disambiguate the old gate's false
            # closures on squints. High-confidence full blinks keep priority.
            was_closed=lid['closed']
            if continuous_lid:lid['closed']=score>=1.
            elif score>=force_at or (candidate and not sustained):lid['closed']=True
            elif score<=reopen_at or sustained or (partial_cue and score<.75):lid['closed']=False
            if continuous_lid and lid['closed']:
                lid['last_full_closure']=t
            channel='squint_'+eye
            partial_score = score
            if continuous_lid:
                previous = lid['partial_score']
                if not lid['closed'] and previous is not None and self.controls.baseline(channel):
                    partial_score = previous + (score - previous) * (1. - math.exp(-dt/.045))
                # A full blink closes immediately and clears the partial-lid
                # filter, so the first reopening frame responds immediately.
                lid['partial_score'] = None if lid['closed'] else partial_score
            if continuous_lid:
                # Keep a visible opening near the high end of a partial squint.
                # The calibrated full-closure endpoint remains exactly zero.
                opening = (1. - closure_curve(partial_score)) ** .72
                visible_squint = self.controls.process(channel, 1. - opening, t,
                    filter_input=True,bypass_smoothing=lid['closed'] or was_closed)
                opening = 1. - self.controls.telemetry[channel]['filtered_input']
            else:
                visible_squint = self.controls.process(channel, squint, t)
                opening = 0. if lid['closed'] else 1. - .65 * visible_squint
            companion=wink_active['right' if eye=='left' else 'left']
            compensation=isolation if companion else 0.
            # Expression-intent shaping only: anatomical closure estimates stay
            # unchanged. Never close an eye or activate widening from this cue.
            opening=max(opening,.9*compensation)
            # Reopening into a squint is still blink recovery. Applying the
            # slower squint-narrowing filter here prolongs apparent closure.
            reopening=lid['opening'] is not None and opening>lid['opening']
            tau=.018 if lid['closed'] or opening>.95 or reopening else .055
            weight=1-math.exp(-dt/tau) if not continuous_lid and (self.controls.baseline(channel) or lid['closed'] or opening>.95) else 1.
            lid['opening']=opening if lid['opening'] is None else lid['opening']+(opening-lid['opening'])*weight
            channel='wide_'+eye
            widened=self.controls.process(channel,float(wide_left if eye=='left' else wide_right),t)
            # Wide must release during blinks/squints; range offsets cannot force
            # a closed eye wide.
            widened*=max(0.,1-visible_squint)
            if lid['closed'] or opening<.75:widened=0.
            lid['wide']+=(widened-lid['wide'])*(1-math.exp(-dt/.06) if self.controls.baseline(channel) else 1.)
            if lid['closed']:lid['wide']=0.
            self.controls.observed(channel,lid['wide'])
            stock_pupil=reading.get('stock_pupil_size')
            if stock_pupil is not None:major=stock_pupil
            if reading['boundary_supported'] and reading['fully_closed_score']<.2 and major is not None and math.isfinite(major) and major>0:
                if p['start'] is None:p['start']=t
                if p['reference'] is None:
                    p['samples'].append(float(major))
                    if t-p['start']>=2.5 and len(p['samples'])>=20:p['reference']=float(np.median(p['samples']))
                p['recent'].append(float(major))
                if p['reference'] is not None:
                    sample=stock_pupil if stock_pupil is not None else np.median(p['recent'])
                    pupil=float(np.clip(.5+(sample/p['reference']-1)/.7,0,1))
                    pupil=self.controls.process('pupil_'+eye,pupil,t)
                    p['value']+=(pupil-p['value'])*(1-math.exp(-dt/.18) if self.controls.baseline('pupil_'+eye) else 1.)
                    p['last_observed']=t
                    measured_pupils.append(p['value'])
            if p['last_observed'] is not None and t-p['last_observed']>.5:
                p['value']=.5
            center=np.zeros(2) if self.common is None and self.cross_amount>0 else self.common
            if center is not None and not continuous:center=center*(1-self.cross_amount)
            partial_output=visible_squint if continuous_lid else float(np.clip((1-lid['opening'])/.65,0,1))
            eyes[eye]={'yaw_deg':None if center is None else float(center[0]+sign*vergence/2),
                       'pitch_deg':None if center is None else float(center[1]),
                       'opening':expressive_lid_opening(lid['opening'], self.controls.config.get('partial_closure_strength', 1.))
                                 if continuous_lid else lid['opening'],
                       'wide':lid['wide'],
                       'squint':partial_output*(1-compensation) if not lid['closed'] else 0.,
                       'pupil':p['value'],'pupil_source':('relative_bigscreen' if stock_pupil is not None else 'relative_geometry') if p['reference'] is not None else 'startup_neutral'}
        self.balance_partial_lids(eyes,tracking,t,dt)
        # Keep occasional per-eye measurement errors from producing a large
        # cosmetic size mismatch. Raw measurements remain available upstream.
        pupil_mean=(eyes['left']['pupil']+eyes['right']['pupil'])/2
        difference=float(np.clip(eyes['left']['pupil']-eyes['right']['pupil'],-.12,.12))
        eyes['left']['pupil']=float(pupil_mean+difference/2)
        eyes['right']['pupil']=float(pupil_mean-difference/2)
        for name,value in [('brow_raise',None if continuous else brow_raise),('brow_lower',brow_lower)]:
            if value is not None:
                target=self.controls.process(name,float(np.clip(value,0,1)),t);previous=self.brow_values[name]
                if self.controls.baseline(name):
                    if previous is not None and abs(target-previous)<.02:target=previous
                    self.brow_values[name]=target if previous is None else previous+(target-previous)*(1-math.exp(-dt/.085))
                else:
                    self.brow_values[name]=target
                self.controls.observed(name,self.brow_values[name])
        brows = self.brow_values.copy()
        if continuous:
            # Fade the linked raise as lowering increases. Widening must never
            # reduce the calibrated lower output.
            raise_amount = max(eye['wide'] for eye in eyes.values())
            lower_amount = brows['brow_lower'] or 0.
            suppression = float(np.clip((lower_amount - .02) / .13, 0., 1.))
            brows['brow_raise'] = raise_amount * (1. - suppression)
        self.controls.publish()
        return {'eyes':eyes,'measured_pupil':sum(measured_pupils)/len(measured_pupils) if measured_pupils else None,
                'cross_amount':self.cross_amount,'cross_intent_controlled':not continuous,'wink_isolation_active':wink_active,
                **brows,
                'note':'Avatar shaping, not raw gaze accuracy. Brow and cross inputs are optional appearance proxies; cross defaults off.'}
