"""One calibration owner. Extend the existing Lab, receipts, graph and promotion logic."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from experiments.io import plain,load,write,sha,digest
from v11 import environment,priors
from v11.metric import check
from v12 import pose
from v13 import manager as original,lab,operators,graph,calibration
from . import feedback,construction,pressure

class Manager(original.Manager):
    def screen(self,ep,owner,index,envs):
        check(not self.lab.lock and self.p["roles"]=={owner:[ep]} and self.task==17,"Out-of-scope screening")
        root=self.lab.root
        name=f'{owner}-screen-{index}'
        out=root/'screen'/name
        for env in envs:
            environment.validate(17,ep,env)
            priors.validate(self.p['physical_prior'],env['model'])
        self.lab.record('proposals/'+name+'.json',dict(episode=ep,owner=owner,candidates=envs))
        receipt=root/'receipts'/(name+'.json')
        if self.lab.live and not receipt.is_file():
            if out.exists():
                import time
                out.rename(out.with_name(out.name+'.incomplete.'+str(time.time_ns())))
            answer=self.lab.services[0].request('screen',ep,out,settings=dict(candidates=envs))
            write(receipt,dict(inputs=digest(envs),response=answer))
        response=load(receipt)
        check(response['inputs']==digest(envs) and load(out/'inputs.json')['candidates']==envs,'Changed screening inputs')
        check(set(response['response']['traces'])=={'inputs.json','screen.npz'},'Unexpected screen output')
        lab.verify_files(out,response['response'])
        ranked=pressure.assess(ep,out)
        self.lab.record('proposals/'+name+'-scores.json',dict(receipt=sha(receipt),ranked=ranked))
        if self.lab.live:print('SCREEN',ep,index,len(envs),'best loss',round(ranked[0]['loss'],5),flush=True)
        return ranked

    def search(self,owner,ep,c):
        if self.task!=17 or self.p['start_env'] or not c['calibration'].get('validated'):return []
        prior=self.p['physical_prior']
        envs=pressure.hypotheses(ep,c,prior)
        if not envs:return []
        rows=self.screen(ep,owner,0,envs)
        if self.p['budget']>=2:
            extra=(pressure.redistribute(ep,c,rows) if any(w['margin']<-.25 for w in rows[0]['windows'])
                   else pressure.refine(ep,c,prior,rows))
            if extra:rows+=self.screen(ep,owner,1,extra)
        # Rank close candidates by worst-case safety across repetitions.
        # A margin above the declared reserve cannot buy additional credit.
        def priority(row):
            reserve=min(.15,max(0.,min(w['margin'] for w in row['windows'])))
            return (row['loss']-reserve,row['loss'])
        return sorted(rows,key=priority)

    def fit(self,owner):
        ep,=self.p['roles'][owner]
        t=self.task
        env=self.base(ep)
        fit=calibration.fit(t,ep,env)
        self.lab.record(f'models/{owner}/support.json',dict(inputs=[fit],bound=fit))
        self.lab.record(f'models/{owner}/initial-{ep}.json',dict(raw=pose.evaluate(t,ep,env),checked=calibration.evaluate(t,ep,env,fit)))
        initial=lab.configuration(env,fit,construction.DEFAULT if t==17 else None)
        active=self.issue(owner,0,{ep:initial},'baseline')
        seen={lab.fingerprint(initial)}
        history=[]
        rejected=[]
        attempts=Counter()
        ranked=None
        for step in range(1,self.p['budget']+1):
            r=self.lab.results[active[0]]
            v=r['row']['verdict']
            if v['accepted']:break
            f=feedback.classify(r['review'],r['graph'],v)
            # Occlusion alone provides no information for changing object physics.
            if v['crf_only_accepted'] and set(f['counts'])<= {'reobserve','missing_landmark'}:break
            if ranked is None:ranked=self.search(owner,ep,initial)
            options=[]
            if ranked:
                for row in ranked:
                    config=lab.configuration(row['environment'],fit,construction.DEFAULT)
                    if lab.fingerprint(config) in seen:continue
                    option=operators.new_item('support_search','station','all',['station'],
                        'Jointly satisfy all trigger, release, contact separation and pose constraints.',
                        {k:v for k,v in row.items() if k!='environment'},config)
                    option["invalidation"]=graph.invalidate(r['graph'],option['affected'])
                    options.append(option)
                    if len(options)>=3:break
            if not options:
                options=operators.choices(t,ep,r,self.p['physical_prior'],seen)
                options=feedback.jointly_registered(t,ep,r,options,seen)+options
                options.extend(operators.combinations(t,rejected,r,seen))
            info,options=feedback.menu(r,options,attempts)
            if not options:break
            for option in options:option['episode']=ep
            index=self.adviser.choose(owner,[r],options,history)
            pick=options[index]
            self.lab.record(f'models/{owner}/menu-{step}.json',dict(current=active,feedback=info,options=options,selected=index))
            op=pick['operator']
            attempts[op]+=1
            c=pick['config']
            seen.add(lab.fingerprint(c))
            ids=self.issue(owner,step,{ep:c},op)
            active=self.compare(owner,active,ids,op)
            history.append(self.decisions[-1])
            if not self.decisions[-1]["promoted"]:rejected.append(pick)
        self.selected[owner]=active
        row=self.lab.results[active[0]]['row']
        c=row['config']
        frozen=original.freeze_rule(t,ep,c)
        check(original.identical(original.transfer(t,ep,frozen),c),'Unreproducible freeze rule')
        self.worlds[owner]=frozen
        self.lab.record('selected/'+active[0]+'.json',dict(task=t,episode=ep,trajectory=row['command_sha256'],config=c))
        self.lab.record(f'models/{owner}/selection.json',dict(trials=active,world=frozen,
            changes=[original.summarize_history(x) for x in history],accepted=row['verdict']['accepted']))

    def issue(self,*args,**kwargs):
        ids=super().issue(*args,**kwargs)
        for key in ids:
            item=self.lab.results[key]
            if item['row']['split']=='calibration':
                report=feedback.classify(item['review'],item['graph'],item['row']['verdict'])
                self.lab.record('feedback/'+key+'.json',report)
        return ids
