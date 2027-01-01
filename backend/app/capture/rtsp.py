"""RTSP helpers: tidy camera URLs, open streams over TCP or UDP and explain why a camera refuses one.

OpenCV/FFmpeg only report "could not open". A camera's answer to one authenticated DESCRIBE tells
apart an unreachable camera, a rejected login and a wrong path, which is what an operator needs to
fix it. Only one login attempt is made per check: some cameras lock RTSP after repeated failures.
"""
import base64
import ctypes
import hashlib
import os
import re
import socket
import threading
from urllib.parse import quote,unquote,urlsplit,urlunsplit
import cv2

SCHEMES={'rtsp','rtsps','http','https'}
_HOST=re.compile(r'(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9](?:[A-Za-z0-9.\-]*[A-Za-z0-9])?)(?::\d{1,5})?(?:[/?#].*)?',re.S)

def normalize_url(url):
    """Trim the URL and percent-encode the user name and password of rtsp:// URLs.

    Camera apps often force symbols into passwords (the Yoosee app does). Typed raw, '@', '#', '?',
    '/' or '%' break URL parsing, and the camera then silently refuses the login."""
    url=url.strip()
    scheme,sep,rest=url.partition('://')
    if not sep or scheme.lower() not in SCHEMES:
        raise ValueError('Stream URL must start with rtsp://, rtsps://, http:// or https://, '
                         'e.g. rtsp://admin:PASSWORD@192.168.1.64:554/onvif1')
    if scheme.lower() not in {'rtsp','rtsps'}: return url
    # The login ends at the last '@' that is followed by a real host (IP address, dotted name,
    # [IPv6] or localhost), so '@' inside the password or later in the path is handled.
    for at in reversed([i for i,ch in enumerate(rest) if ch=='@']):
        userinfo,host=rest[:at],rest[at+1:]
        match=_HOST.fullmatch(host)
        name=match.group(1) if match else ''
        if match and ('.' in name or name.startswith('[') or name.lower()=='localhost'):
            user,colon,password=userinfo.partition(':')
            login=quote(unquote(user),safe='')+(':'+quote(unquote(password),safe='') if colon else '')
            return f'{scheme}://{login}@{host}'
    return url

_OPTIONS='OPENCV_FFMPEG_CAPTURE_OPTIONS'
OPEN_MS,READ_MS=5000,3000
_open_lock=threading.Lock()  # FFmpeg options are process-wide while a stream is being opened
_udp={}  # host:port -> whether the next attempt uses UDP

def _set_env(name,value):
    os.environ[name]=value
    # OpenCV's FFmpeg plugin reads the old msvcrt environment, which os.environ does not update on Windows.
    if os.name=='nt': ctypes.cdll.msvcrt._putenv(f'{name}={value}'.encode())
    if not value: del os.environ[name]

def open_stream(url):
    """VideoCapture for a network camera, released when no picture arrives.

    FFmpeg prefers TCP and moves to UDP only if the camera refuses TCP. Some cameras (Yoosee) accept TCP but send
    nothing, so an attempt without a picture makes the next one for that camera use the other transport."""
    parts=urlsplit(url); camera=parts.netloc.rpartition('@')[2]
    rtsp=parts.scheme.lower()=='rtsp' and _OPTIONS not in os.environ  # an operator's own FFmpeg options win
    udp=_udp.get(camera,False)
    with _open_lock:
        # Native decoder diagnostics can contain credentials embedded in stream URLs.
        if 'OPENCV_FFMPEG_LOGLEVEL' not in os.environ: _set_env('OPENCV_FFMPEG_LOGLEVEL','-8')
        cv2.utils.logging.setLogLevel(0)  # cv2.setLogLevel does not exist in OpenCV 5
        if rtsp and udp: _set_env(_OPTIONS,'rtsp_transport;udp')
        try: capture=cv2.VideoCapture(url,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,OPEN_MS,cv2.CAP_PROP_READ_TIMEOUT_MSEC,READ_MS])
        finally:
            if rtsp and udp: _set_env(_OPTIONS,'')
    if rtsp and not (capture.isOpened() and capture.grab()):
        capture.release(); _udp[camera]=not udp
    return capture

def _md5(text): return hashlib.md5(text.encode()).hexdigest()

def _authorization(challenges,user,password,method,uri):
    """Authorization header for the strongest offered scheme (Digest, then Basic)."""
    for challenge in sorted(challenges,key=lambda c:not c.lower().startswith('digest')):
        scheme=challenge.split(' ',1)[0].lower()
        params=dict(re.findall(r'(\w+)\s*=\s*"?([^",]*)"?',challenge))
        if scheme=='basic': return 'Basic '+base64.b64encode(f'{user}:{password}'.encode()).decode()
        if scheme=='digest':
            realm,nonce=params.get('realm',''),params.get('nonce','')
            ha1,ha2=_md5(f'{user}:{realm}:{password}'),_md5(f'{method}:{uri}')
            header=f'Digest username="{user}", realm="{realm}", nonce="{nonce}", uri="{uri}"'
            if 'auth' in params.get('qop','').split(','):
                nc,cnonce='00000001',os.urandom(8).hex()
                header+=f', response="{_md5(f"{ha1}:{nonce}:{nc}:{cnonce}:auth:{ha2}")}", qop=auth, nc={nc}, cnonce="{cnonce}"'
            else:
                header+=f', response="{_md5(f"{ha1}:{nonce}:{ha2}")}"'
            if 'opaque' in params: header+=f', opaque="{params["opaque"]}"'
            return header
    return None

def _request(sock,method,url,cseq,extra=None):
    lines=[f'{method} {url} RTSP/1.0','Accept: application/sdp',f'CSeq: {cseq}','User-Agent: SHSMS']  # same order as FFmpeg
    lines+=[f'{k}: {v}' for k,v in (extra or {}).items()]
    sock.sendall(('\r\n'.join(lines)+'\r\n\r\n').encode())
    data=b''
    while b'\r\n\r\n' not in data and len(data)<65536:
        chunk=sock.recv(4096)
        if not chunk: break
        data+=chunk
    head=data.split(b'\r\n\r\n',1)[0].decode('latin1').split('\r\n')
    match=re.match(r'RTSP/1\.\d\s+(\d{3})',head[0]) if head else None
    headers={}
    for line in head[1:]:
        if ':' in line:
            key,value=line.split(':',1); headers.setdefault(key.strip().lower(),[]).append(value.strip())
    return (int(match.group(1)) if match else None),headers

def stream_failed():
    return 'stream_failed','Camera nhận đăng nhập nhưng không gửi hình. Với Yoosee thử đổi /onvif1 thành /onvif2, và tắt app đang xem camera.'

def check(url,timeout=4.0):
    """(reason, message) explaining why the RTSP stream cannot be described, or (None, None).

    Reasons: unreachable, no_rtsp_reply, login_required, login_rejected, path_not_found, camera_error."""
    parts=urlsplit(url)
    if parts.scheme.lower()!='rtsp' or not parts.hostname: return None,None
    host,port=parts.hostname,parts.port or 554
    user,password=unquote(parts.username or ''),unquote(parts.password or '')
    netloc=(f'[{host}]' if ':' in host else host)+f':{port}'
    target=urlunsplit(('rtsp',netloc,parts.path or '/',parts.query,''))  # never send credentials in the URL
    try: sock=socket.create_connection((host,port),timeout)
    except OSError:
        return 'unreachable',f'Không kết nối được tới {host}:{port}. Kiểm tra camera đang bật, cùng mạng Wi-Fi với máy này và đúng địa chỉ IP (router có thể đã cấp IP khác).'
    try:
        with sock:
            sock.settimeout(timeout)
            status,headers=_request(sock,'DESCRIBE',target,1)
            authenticated=False
            if status==401 and user:
                header=_authorization(headers.get('www-authenticate',[]),user,password,'DESCRIBE',target)
                if header:
                    status,headers=_request(sock,'DESCRIBE',target,2,{'Authorization':header}); authenticated=True
    except OSError:
        return 'no_rtsp_reply',f'Camera {host}:{port} không trả lời yêu cầu RTSP. Kiểm tra đã bật RTSP/NVR trong app của camera.'
    if status==200: return None,None
    if status is None:
        return 'no_rtsp_reply',f'Camera {host}:{port} không trả lời yêu cầu RTSP. Kiểm tra đã bật RTSP/NVR trong app của camera.'
    if status==401 and not user:
        return 'login_required','Camera yêu cầu đăng nhập: thêm tên và mật khẩu vào URL, ví dụ rtsp://admin:MẬT_KHẨU@IP:554/onvif1.'
    if authenticated and status in (400,401,403):
        return 'login_rejected',(f'Camera từ chối tên/mật khẩu (RTSP {status}). Với camera Yoosee: đặt lại mật khẩu ở mục '
                                 'Kết nối NVR trong app, rút điện camera 10 giây rồi thử lại một lần.')
    if status==404: return 'path_not_found',f'Camera không có đường dẫn {parts.path or "/"}. Với Yoosee thử /onvif1 hoặc /onvif2.'
    return 'camera_error',f'Camera trả lời RTSP {status}.'
