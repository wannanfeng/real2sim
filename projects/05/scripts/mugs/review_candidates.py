from queue05 import *
def lift_exit(h=4):
    return move(base,[[579,0,0,0],[591,0,0,h],[596,0,0,h],[611,0,0,0]])
def pulse(d,x=0,z=0):
    return move(lift_exit(),[[528,0,0,0],[533,x*.20,d*.12,z*.12],[539,x,d,z],[549,0,0,0]])
def press(y=15.5,x=0,z=0,h=8):
    return move(lift_exit(h),[[528,0,0,0],[532,.2*x,.1*y,.2*z],[537,x,y,z],[549,0,0,0]])
def delay(r,d=6):
    return move(r,[[537,0,0,0],[541,-d*.4,0,0],[546,-d,0,0],[551,-d*.8,0,0],[559,0,0,0],[560,0,0,0]])
def soften(r,dy,tail):
    return move(r,[[539,0,0,0],[540,0,0,0],[549,0,dy,0],[558,0,dy*.4,0],[571,0,tail,0],[575,0,tail,0],[588,0,0,0],[589,0,0,0]])
