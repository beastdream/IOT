"""Connect Telegram alerts: check the bot token, find the chat ID, save both to .env and send a test message.

Run from a terminal: .\\.venv\\Scripts\\python.exe scripts\\setup_telegram.py
The token is typed hidden, written only to .env and never printed.
"""
import getpass
import os
import re
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # SHSMS_DATA_DIR may be relative, as in scripts/run.ps1
sys.path.insert(0,str(ROOT))
from backend.app.services.delivery import DeliveryError,TelegramService

ENV=ROOT/'.env'
TOKEN_FORMAT=re.compile(r'\d+:[A-Za-z0-9_-]{30,}')

def write_env(path,updates):
    """Set the given keys in place, keeping every other line, comment and line ending."""
    text=path.read_bytes().decode('utf-8-sig')
    eol='\r\n' if '\r\n' in text else '\n'
    lines,left=text.splitlines(),dict(updates)
    for i,line in enumerate(lines):
        key=line.split('=',1)[0].strip()
        if '=' in line and key in left: lines[i]=f'{key}={left.pop(key)}'
    lines+=[f'{key}={value}' for key,value in left.items()]
    temp=path.with_name(path.name+'.tmp')
    temp.write_bytes((eol.join(lines)+eol).encode('utf-8'))
    temp.replace(path)

def find_chats(service):
    """Chats that recently contacted the bot, as {chat_id: name}."""
    chats={}
    for update in service.request('getUpdates',{'timeout':5}):
        for kind in ('message','edited_message','channel_post','my_chat_member'):
            chat=update.get(kind,{}).get('chat')
            if chat: chats[chat['id']]=chat.get('title') or ' '.join(v for v in (chat.get('first_name'),chat.get('last_name')) if v) or str(chat['id'])
    return chats

def ask_token(service):
    while True:
        token=getpass.getpass('\nDán bot token rồi Enter (không hiện ra màn hình'+('; bỏ trống = giữ token đang có' if os.getenv('TELEGRAM_BOT_TOKEN') else '')+'): ').strip()
        token=token or os.getenv('TELEGRAM_BOT_TOKEN','')
        if not TOKEN_FORMAT.fullmatch(token):
            print('Token không đúng dạng 123456789:AA... Copy lại từ @BotFather.'); continue
        os.environ['TELEGRAM_BOT_TOKEN']=token
        try: return service.request('getMe',{})['username']
        except DeliveryError as exc: print(exc)

def ask_chat(service,bot):
    print(f'\nMở https://t.me/{bot} và bấm Start (hoặc gửi một tin bất kỳ).')
    print(f'Muốn gửi vào nhóm: thêm @{bot} vào nhóm rồi gửi /start@{bot} trong nhóm.')
    print('Đang chờ tin nhắn (tối đa 3 phút)...')
    deadline=time.monotonic()+180
    chats={}
    while not chats and time.monotonic()<deadline:
        chats=find_chats(service)
        if not chats: time.sleep(1)
    while chats:
        items=list(chats.items())
        for i,(_,name) in enumerate(items,1): print(f'  {i}. {name}')
        choice=input(f'Gửi cảnh báo vào chat số mấy? (1-{len(items)}, r = tìm lại): ').strip().lower()
        if choice=='r': chats=find_chats(service) or chats; continue
        if choice.isdigit() and 1<=int(choice)<=len(items): return items[int(choice)-1][0]
    raise SystemExit('Không nhận được tin nhắn nào. Bấm Start trong chat với bot rồi chạy lại script.')

def yes(question): return input(question+' (y/n): ').strip().lower() in {'y','yes','c','co','có'}

def main():
    for stream in (sys.stdout,sys.stderr): stream.reconfigure(encoding='utf-8',errors='replace')
    if not ENV.exists(): raise SystemExit('Chưa có file .env. Chạy scripts\\setup.ps1 trước.')
    from backend.app.core.config import load_settings,save_settings  # also loads .env
    service=TelegramService(ROOT,None)
    print('Chưa có bot? Mở Telegram, chat với @BotFather, gửi /newbot và làm theo để nhận token.')
    bot=ask_token(service)
    print(f'Token đúng, bot là @{bot}.')
    os.environ['TELEGRAM_CHAT_ID']=str(ask_chat(service,bot))
    service.send_message('✅ SHSMS đã kết nối. Cảnh báo vi phạm mũ bảo hộ sẽ được gửi vào đây.')
    write_env(ENV,{key:os.environ[key] for key in ('TELEGRAM_BOT_TOKEN','TELEGRAM_CHAT_ID')})
    print('Đã gửi tin thử và lưu vào .env.')
    settings=load_settings()
    settings.telegram_enabled=yes('\nBật gửi cảnh báo Telegram?')
    if settings.telegram_enabled and not settings.external_simulation:
        settings.external_simulation=yes('Gửi cả vi phạm từ video demo? (áp dụng cho mọi dịch vụ đang bật)')
    save_settings(settings)
    print('\nXong. Nếu ứng dụng đang chạy, hãy tắt và chạy lại scripts\\run.ps1 để nhận cấu hình mới.')

if __name__=='__main__':
    try: main()
    except DeliveryError as exc: raise SystemExit(str(exc))
    except (KeyboardInterrupt,EOFError): raise SystemExit('\nĐã hủy, không thay đổi gì thêm.')
