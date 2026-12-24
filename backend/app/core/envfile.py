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
