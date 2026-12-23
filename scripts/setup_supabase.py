"""Connect Supabase storage: check the project URL and secret key, make sure the tables and the evidence
bucket exist, save both to .env and turn uploads on.

Run from a terminal: .\\.venv\\Scripts\\python.exe scripts\\setup_supabase.py
The key is typed hidden, written only to .env and never printed.
"""
import base64
import getpass
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # SHSMS_DATA_DIR may be relative, as in scripts/run.ps1
sys.path.insert(0,str(ROOT))
from backend.app.core.envfile import write_env
from backend.app.services.delivery import DeliveryError,SupabaseService

ENV=ROOT/'.env'
MIGRATION=ROOT/'migrations'/'001_initial.sql'

def key_problem(key):
    """Why the backend cannot use this key, or None. Publishable and anon keys cannot write: the tables revoke them."""
    if key.startswith('sb_secret_'): return None
    if key.startswith('sb_publishable_'): return 'Đây là publishable key. Cần secret key (sb_secret_...), nằm ngay bên dưới.'
    if key.startswith('eyJ'):
        try:
            part=key.split('.')[1]
            role=json.loads(base64.urlsafe_b64decode(part+'='*(-len(part)%4))).get('role')
        except (IndexError,ValueError): return 'Khóa không đúng dạng. Copy lại từ Supabase.'
        return None if role=='service_role' else f'Đây là khóa {role}. Cần secret key (sb_secret_...) hoặc service_role.'
    return 'Khóa không đúng dạng. Copy secret key (sb_secret_...) từ Supabase.'

def ask_url():
    current=os.getenv('SUPABASE_URL','')
    while True:
        url=(input('\nProject URL (dạng https://abcd.supabase.co'+(f'; bỏ trống = giữ {current}' if current else '')+'): ').strip() or current).rstrip('/')
        host=url.split('://',1)[-1]
        local=url.startswith('http://') and host.split(':')[0] in {'127.0.0.1','localhost'}  # supabase start
        if ((url.startswith('https://') and '.' in host) or local) and '/' not in host: return url
        print('URL phải có dạng https://<mã project>.supabase.co (Project Settings → Data API).')

def ask_key():
    current=os.getenv('SUPABASE_SERVICE_KEY','')
    while True:
        key=getpass.getpass('Dán secret key rồi Enter (không hiện ra màn hình'+('; bỏ trống = giữ khóa đang có' if current else '')+'): ').strip() or current
        problem=key_problem(key)
        if not problem: return key
        print(problem)

def copy_to_clipboard(path):
    """Best effort, Windows only: lets the user paste the migration straight into the SQL Editor."""
    if os.name!='nt': return False
    command=f"Get-Content -Raw -Encoding UTF8 -LiteralPath '{path}' | Set-Clipboard"
    try: return subprocess.run(['powershell','-NoProfile','-Command',command],capture_output=True,timeout=20).returncode==0
    except (OSError,subprocess.SubprocessError): return False

def yes(question): return input(question+' (y/n): ').strip().lower() in {'y','yes','c','co','có'}

def connect(service):
    """Ask until the project answers with the tables and the bucket in place. Returns the test result."""
    os.environ['SUPABASE_URL']=ask_url()
    os.environ['SUPABASE_SERVICE_KEY']=ask_key()
    while True:
        try: return service.test()
        except DeliveryError as exc:
            message=str(exc)
            print(message)
            if 'migrations/001_initial.sql' in message:
                copied=copy_to_clipboard(MIGRATION)
                print('\nTrong Supabase: menu trái → SQL Editor → New query.')
                print('Nội dung SQL đã được copy, chỉ cần nhấn Ctrl+V' if copied else f'Mở file {MIGRATION}, copy toàn bộ rồi dán vào', '→ bấm Run.')
                if input('Chạy xong thì nhấn Enter để kiểm tra lại (q = thoát): ').strip().lower()=='q':
                    raise SystemExit('Đã thoát, chưa lưu gì.')
            elif 'SUPABASE_URL' in message: os.environ['SUPABASE_URL']=ask_url()
            else: os.environ['SUPABASE_SERVICE_KEY']=ask_key()

def main():
    for stream in (sys.stdout,sys.stderr): stream.reconfigure(encoding='utf-8',errors='replace')
    if not ENV.exists(): raise SystemExit('Chưa có file .env. Chạy scripts\\setup.ps1 trước.')
    from backend.app.core.config import load_settings,save_settings  # also loads .env
    print('Mở https://supabase.com/dashboard và chọn project (chưa có thì bấm New project).')
    print('Project URL: Project Settings → Data API.  Secret key: Project Settings → API Keys → Secret keys.')
    result=connect(SupabaseService(ROOT,None))
    write_env(ENV,{key:os.environ[key] for key in ('SUPABASE_URL','SUPABASE_SERVICE_KEY')})
    print(f"Kết nối được: đã có bảng dữ liệu và bucket {result['bucket']}. Đã lưu vào .env.")
    settings=load_settings()
    settings.supabase_enabled=yes('\nBật lưu vi phạm và ảnh lên Supabase?')
    if settings.supabase_enabled and not settings.external_simulation:
        settings.external_simulation=yes('Lưu cả vi phạm từ video demo? (áp dụng cho mọi dịch vụ đang bật)')
    save_settings(settings)
    print('\nXong. Nếu ứng dụng đang chạy, hãy tắt và chạy lại scripts\\run.ps1 để nhận cấu hình mới.')
    print('Bản trên Render: service → Environment → thêm SUPABASE_URL và SUPABASE_SERVICE_KEY (lấy từ file .env).')

if __name__=='__main__': main()
