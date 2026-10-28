"""Local review server: live result imports and one shared copy of each source WAV."""
import argparse
import json
import mimetypes
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote,urlparse
from build_data import ROOT,build


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        path=urlparse(self.path).path
        if path=='/api/data':
            try:
                body=json.dumps(build(),ensure_ascii=False).encode()
                self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except Exception as exc:self.send_error(500,str(exc))
            return
        return super().do_GET()

    def translate_path(self,path):
        path=unquote(urlparse(path).path)
        if path=='/':return str(ROOT/'web_review/index.html')
        if path in ['/index.html','/app.js','/style.css','/data.json']:return str(ROOT/'web_review'/path.removeprefix('/'))
        if path.startswith('/audio/'):
            target=(ROOT/path.removeprefix('/')).resolve()
            if target.is_relative_to((ROOT/'audio').resolve()) and target.suffix.lower()=='.wav':return str(target)
        return str(ROOT/'web_review/.not-found')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8765);parser.add_argument('--host',default='127.0.0.1');args=parser.parse_args()
    server=ThreadingHTTPServer((args.host,args.port),Handler)
    print(f'Clip Review: http://{args.host}:{args.port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
