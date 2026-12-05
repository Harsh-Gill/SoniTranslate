"""Run the unmodified application routes with a loopback-only lab GPU transport."""
import argparse
import io
import json
from pathlib import Path
import sys


def main(args):
    source=Path(args.source).resolve()
    sys.path[:0]=[str(source/'webapp'),str(source)]
    config=json.loads(Path(args.transport).read_text())
    if type(config['port']) is not int or not 1024<=config['port']<=65535:
        raise ValueError('Invalid loopback lab transport port')
    import requests
    import gpu_client
    original=gpu_client.GpuClient.__init__

    def invoke(**request):
        body=json.loads(request['Payload'])
        response=requests.post(f"http://127.0.0.1:{config['port']}/",json=body,
            headers={'Authorization':'Bearer '+config['token']},timeout=(5,70))
        if response.status_code!=200:
            return {'FunctionError':'Unhandled','Payload':io.BytesIO(b'{"errorType":"LabTransportError"}')}
        return {'Payload':io.BytesIO(response.content)}

    def constructor(self,cfg,*a,**kw):
        if cfg.get('function')==config['function'] and kw.get('invoke') is None:
            kw['invoke']=invoke
        original(self,cfg,*a,**kw)
    gpu_client.GpuClient.__init__=constructor
    import uvicorn
    uvicorn.run('main:app',host='127.0.0.1',port=args.port,workers=1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True)
    p.add_argument('--transport',required=True);p.add_argument('--port',type=int,default=18768)
    main(p.parse_args())
