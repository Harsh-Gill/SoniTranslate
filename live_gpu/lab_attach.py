"""Loopback-only test transport for a single already-budgeted, owned GPU.

This never rents instances, changes IAM, or shares operator credentials with the
candidate app. Production pool/command keys are not read or written here.
"""
import hmac
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class AttachOnlyBroker:
    def __init__(self, s3, ec2, bucket, prefix, deadline, validate, log=lambda *a, **k: None):
        self.s3,self.ec2,self.bucket,self.prefix=s3,ec2,bucket,prefix
        self.deadline,self.validate,self.log=deadline,validate,log
        self.instance_id=None;self.armed=False;self.start_requested=False
        self.lock=threading.RLock()

    def read(self,key,default=None):
        try:return json.loads(self.s3.get_object(Bucket=self.bucket,Key=self.prefix+key)['Body'].read())
        except Exception as error:
            if getattr(error,'response',{}).get('Error',{}).get('Code') in ('NoSuchKey','404'):return default
            raise

    def put(self,key,value):
        self.s3.put_object(Bucket=self.bucket,Key=self.prefix+key,Body=json.dumps(value).encode(),
                           ContentType='application/json',ServerSideEncryption='AES256')

    def signed(self,key,method='get_object'):
        return self.s3.generate_presigned_url(method,Params={'Bucket':self.bucket,'Key':self.prefix+key},ExpiresIn=3600)

    def state(self):
        return self.ec2.describe_instances(InstanceIds=[self.instance_id])['Reservations'][0]['Instances'][0]['State']['Name']

    def handle(self,event):
        token=event.get('token','')
        if not isinstance(token,str) or not re.fullmatch('[a-f0-9]{32}',token):raise ValueError('Invalid lab token')
        key='jobs/'+token+'/'
        with self.lock:
            op=event.get('op')
            if op=='prepare':
                self.put(key+'options.json',self.validate(event.get('options',{})))
                pool=self.read('pool.json',{})
                if not pool.get('active_token'):
                    command=self.read('command.json',{})
                    command['upload_hold_until']=min(self.deadline,time.time()+330)
                    self.put('command.json',command)
                return {'upload_url':self.signed(key+'input','put_object')}
            if op=='launch':
                if not self.armed or not self.instance_id:return {'status':'busy'}
                lease=self.read(key+'lease.json')
                if lease:return {'status':'launched','instance_id':self.instance_id,'warm_reused':True}
                if time.time()>self.deadline-60:raise RuntimeError('Lab absolute GPU deadline reached')
                state=self.state()
                if state=='stopped' and not self.start_requested:
                    self.ec2.start_instances(InstanceIds=[self.instance_id]);self.start_requested=True
                    self.log('stopped_worker_start_requested',instance_id=self.instance_id)
                    return {'status':'busy'}
                if state!='running':return {'status':'busy'}
                pool=self.read('pool.json',{})
                heartbeat=self.read('pool-report.json',{})
                if pool.get('active_token') or heartbeat.get('status')!='idle' or time.time()-heartbeat.get('epoch',0)>12:
                    return {'status':'busy'}
                options=self.read(key+'options.json')
                if not options:raise ValueError('Unprepared lab job')
                size=self.s3.head_object(Bucket=self.bucket,Key=self.prefix+key+'input')['ContentLength']
                if not 0<size<=2*1024**3:raise ValueError('Invalid lab input size')
                self.put('pool.json',{'active_token':token})
                self.put(key+'lease.json',{'requested_epoch':time.time(),'instance_id':self.instance_id})
                job={**options,'token':token,'input_url':self.signed(key+'input'),
                     'report_url':self.signed(key+'report.json','put_object'),
                     'transcript_url':self.signed(key+'transcript.json','put_object'),
                     'background_url':self.signed(key+'background.wav','put_object'),
                     'video_url':self.signed(key+'video.mp4','put_object')}
                self.put('command.json',job)
                self.log('lab_task_attached',task=options['task'],instance_id=self.instance_id)
                return {'status':'launched','instance_id':self.instance_id,'warm_reused':True}
            if op=='poll':
                report=self.read(key+'report.json',{'status':'queued','stage':'booting'})
                report['instance_state']=self.state()
                if report.get('status')=='complete':
                    names=report.get('artifacts',[])
                    if not set(names)<={'transcript.json','background.wav','video.mp4'}:raise ValueError('Invalid lab artifacts')
                    report['result_urls']={name:self.signed(key+name) for name in names}
                return report
            if op=='close':
                lease=self.read(key+'lease.json')
                if not lease:return {'terminated':True}
                report=self.read(key+'report.json',{})
                if report.get('status')!='complete':raise RuntimeError('Lab GPU task did not complete; owned-worker watchdog remains active')
                pool=self.read('pool.json',{})
                if pool.get('active_token')==token:self.put('pool.json',{'active_token':None})
                elapsed=max(0,time.time()-lease['requested_epoch'])
                return {'terminated':False,'warm_released':True,'lease_seconds_observed':elapsed,
                        'estimated_compute_usd':elapsed/3600*.526}
            raise ValueError('Unsupported lab operation')


def serve(broker,token,port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token):
                self.send_error(403);return
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=8192:self.send_error(413);return
            try:
                result=broker.handle(json.loads(self.rfile.read(size)));body=json.dumps(result).encode()
                self.send_response(200)
            except Exception as error:
                body=json.dumps({'error_type':type(error).__name__}).encode();self.send_response(503)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)
