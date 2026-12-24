from submit import *
def back(name,parent,why,knots,stop=None):
 k=load(D/parent/'config.json')['adapter']['ik']['1']
 if k[-1][0][0]>=1040:k=k[:-1]
 submit(name,parent,why,{1:k+[knots]},stop=stop)
