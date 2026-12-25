"""Independently declared station parameters for the public recording pilot."""
from .source import VENDOR,vendor
from .robot import Control
import json


def profile():
    source=vendor()
    file='i2rt/robots/config/yam_v1.yml'
    values={k:json.loads(s) for line in (VENDOR/file).read_text().splitlines() if ':' in line
            for k,s in [line.split(':',1)] if k in ('kp','kd','gravity_comp_factor')}
    c=Control()
    for k,v in [('kp',c.kp),('kd',c.kd),('gravity_comp_factor',c.gravity_factor)]:
        if values[k]!=list(v[:6]):
            raise ValueError('Wrong vendor profile '+k)
    return dict(mount=[[.350,-.052,-.009,90.],[.868,-.055,-.009,90.]],
                robot=source['upstream'],commit=source['revision'],vendor_joint_parameters=values,
                registration='Independent fixture translation estimates from public #159. '
                'XY uses visual button centers minus approximate local FK near loading. '
                'Z is a shared support-height hypothesis. Pitch and yaw are nominal.',
                station_limits='Arm force bounds, drive latency, pad friction and linear slide gains are engineering estimates. '
                'Jaw slew approximates the high-percentile measured closing speed. '
                'The public gripper motor coefficients have different units from the linear drives.')
