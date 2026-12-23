"""Inject faults only into an isolated installation and new test-owned runs."""
from contextlib import contextmanager
import json
from pathlib import Path
import struct
import subprocess
from time import monotonic
from uuid import uuid4

from installed_checks import (HERE, REPORTS, children, clean_env, install, kill_worker, post, processes,
                              sha, wait, window)
from test_engine import check_job_inlets


class Desktop:
    def __init__(self, dest):
        self.dest = dest
        self.probe = None
        self.proc = None
        self.pids = set()

    def start(self):
        portfile = self.dest / 'webview/EBWebView/DevToolsActivePort'
        previous = portfile.stat().st_mtime_ns if portfile.exists() else -1
        env = {**clean_env(), 'WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS': '--remote-debugging-port=0'}
        self.proc = subprocess.Popen([self.dest / 'TM1.exe'], cwd=self.dest, env=env)
        self.pids.add(self.proc.pid)
        self.run = wait(lambda: next((self.dest / 'runs').glob('*-' + str(self.proc.pid)), None))
        wait(lambda: portfile.exists() and portfile.stat().st_mtime_ns != previous and portfile.stat().st_size > 0)
        port = portfile.read_text().splitlines()[0]
        wait(lambda: list((self.dest / 'exchange').glob('*/session.lock')) and children(self.proc.pid))
        self.probe = subprocess.Popen(['node', str(HERE / 'probe_webview.mjs'), port], cwd=HERE,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf8')
        print('Test page:', self.probe.stdout.readline(), flush=True)
        self.js('''Object.assign(window,{
          q:s=>document.querySelector(s), text:s=>q(s)?.textContent||'',
          button:s=>[...document.querySelectorAll('button')].find(b=>b.textContent===s&&!b.disabled),
          rpc:(method,args)=>window.__TAURI_INTERNALS__.invoke(method,{generation:window.gen,...args}),
          edit:(e,v)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(e,String(v));e.dispatchEvent(new Event('input',{bubbles:true}))},
          click:s=>button(s).click(),
          grid:()=>[...document.querySelectorAll('.counts input')].map(x=>Number(x.value)),
          hit:(s,x,y)=>{let c=q(s),b=c.getBoundingClientRect();c.dispatchEvent(new MouseEvent('click',{bubbles:true,clientX:b.left+x*b.width,clientY:b.top+y*b.height}))},
          size:s=>{let c=q(s);return [devicePixelRatio,c.clientWidth,c.clientHeight,c.width,c.height]},
        });true''')
        self.until("q('.plan svg')")
        self.generation = self.js("rpc('connect',{}).then(s=>window.gen=s.generation)")
        self.worker = children(self.proc.pid)[0]
        self.pids.add(self.worker)
        print('Connected', self.proc.pid, self.worker, self.run.name, flush=True)

    def js(self, expression):
        self.probe.stdin.write(json.dumps(expression)+'\n')
        self.probe.stdin.flush()
        result = json.loads(self.probe.stdout.readline())
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result.get('data')

    def until(self, condition, timeout=20):
        try:
            wait(lambda: self.js('Boolean('+condition+')'), timeout)
        except TimeoutError:
            print('Timeout:', condition, self.js("[text('.status'),text('[role=alert]'),text('header'),text('footer')]") )
            raise

    def air(self):
        self.js("q('.project>button').click()")
        self.until("q('.menu button')")
        self.js("document.querySelectorAll('.menu button')[1].click()")
        self.until("grid().join()==='8,6,4'&&q('.plan svg')")
        self.js("document.querySelectorAll('.counts input').forEach((e,i)=>edit(e,[48,24,24][i]))")
        self.until("text('footer').includes('48 × 24 × 24')&&button('开始计算')")

    def solve(self):
        self.js("click('开始计算')")
        self.until("text('.status').includes('计算中')&&button('暂停')")
        jid = self.js("rpc('job',{action:'status'}).then(s=>s.id)")
        child = self.run / 'jobs' / jid
        pid = next(row['data']['child_pid'] for row in map(json.loads, (child/'events.jsonl').read_text().splitlines())
                   if row['type'] == 'control' and row['data'].get('action') == 'spawned')
        assert pid in children(self.proc.pid)
        self.pids.add(pid)
        return child, pid

    def stop(self, active=False):
        start = monotonic()
        assert post(wait(lambda: window(self.proc.pid)), 0x10, 0, 0)
        if active:
            confirm = wait(lambda: window(self.proc.pid, '关闭工作台'), 5)
            assert post(confirm, 0x111, 6, 0)
        assert self.proc.wait(timeout=15) == 0
        wait(lambda: not self.pids.intersection(processes()), 3)
        assert not any((self.dest / 'exchange').iterdir())
        return {'closedPids':sorted(self.pids), 'ms':(monotonic()-start)*1000, 'confirmation':active}

    def cleanup(self):
        if self.probe:
            self.probe.stdin.close()
            try:
                self.probe.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.probe.kill()
                self.probe.wait()
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=10)


def assert_error(ui, expression, expected):
    message = ui.js('('+expression+').then(()=>null,e=>String(e))')
    assert message and expected in message, (expected, message)
    return message


def probe_dpi(ui):
    rows = []
    for factor in [None, 1.5, 2, None]:
        if factor:
            ui.js(dict(method='Emulation.setDeviceMetricsOverride', params=dict(width=1300, height=760,
                                                                               deviceScaleFactor=factor, mobile=False)))
        else:
            ui.js(dict(method='Emulation.clearDeviceMetricsOverride', params={}))
        ui.js("q('[data-view=\"+Z\"]').click()")
        ui.until("q('.surface canvas').width===Math.floor(q('.surface canvas').clientWidth*Math.min(devicePixelRatio,2))")
        size3 = ui.js("size('.surface canvas')")
        assert not factor or size3[0] == factor
        # The full-face ports locate the projected domain independently of legend clearance.
        ui.js('''{const s=size('.surface canvas'),port=face=>q(`[data-port=${face}] circle`),
          left=port('x_min').cx.baseVal.value,right=port('x_max').cx.baseVal.value,
          top=port('y_max').cy.baseVal.value,bottom=port('y_min').cy.baseVal.value;
          hit('.surface canvas',(left+(right-left)*19.5/48)/s[1],(bottom-(bottom-top)*14.5/24)/s[2])}''')
        ui.until("q('.readings h3 button')&&q('.scale .pointer')")
        xyz = ui.js("text('.readings')")
        assert ui.js("q('.pointer').dataset.kelvin===q('.reading').dataset.exact&&!q('.scene-frame .hint')")
        ui.js("q('.readings button').click()")
        ui.until("!q('.pointer,.reading,.readings button,.surface .probe:not([hidden])')")
        ui.js("click('二维')")
        ui.until("q('.plot canvas')?.hasAttribute('height')")
        # The plot and its backing store have separate ResizeObservers. Sample one settled frame.
        ui.js('new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true))))')
        def plot_size():
            s = ui.js("size('.plot canvas')")
            return s if all(abs(s[i+2]-s[0]*s[i]) <= 2 for i in (1, 2)) else None
        size2 = wait(plot_size)
        ui.js("hit('.plot canvas',.47,.53)")
        ui.until("q('.hint button')")
        xy = ui.js("text('.hint')")
        assert ui.js("q('.pointer').dataset.kelvin===q('.reading').dataset.exact")
        rows.append(dict(factor=factor, xyz=xyz, xy=xy, size3=size3, size2=size2))
        print(rows[-1], flush=True)
        assert '单元索引（从 0 起）19，14，23' in xyz and '22，11，12' in xy, (xyz, xy)
        assert abs(size2[3]-size2[0]*size2[1])<=2 and abs(size2[4]-size2[0]*size2[2])<=2
        ui.js("click('三维')")
        ui.until("q('.scene[data-ready=true]')")
    return rows


@contextmanager
def peer_session(dest):
    engine = dest / 'engine'
    store = dest / 'tmp' / 'peer-jobs'
    env = {**clean_env(), 'TM1_FIELD_EXCHANGE_ROOT': str(dest / 'exchange')}
    with subprocess.Popen([engine/'python/python.exe', '-B', 'main.py', 'worker', '--job-store', store], cwd=engine,
                          env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as peer:
        def rpc(seq, method, params):
            data = json.dumps(dict(jsonrpc='2.0', id=str(seq), method=method, params=params)).encode()
            peer.stdin.write(struct.pack('>I', len(data)) + data)
            peer.stdin.flush()
            length, = struct.unpack('>I', peer.stdout.read(4))
            reply = json.loads(peer.stdout.read(length))
            assert 'result' in reply, reply
            return reply['result']
        try:
            hello = rpc(1, 'protocol.hello', dict(client='tests', protocols=['tm1.protocol/1']))
            config = json.loads((engine / 'examples/cases/air_3d.json').read_text())
            mesh = rpc(2, 'geometry.export_lattice_mesh', dict(config=config, phase='S', detail='low'))
            path = dest / 'exchange' / hello['field_exchange_session'] / (mesh['resource_id']+'.bin')
            digest = sha(path)
            yield path.parent, peer.pid
            assert peer.poll() is None and sha(path) == digest
            assert rpc(3, 'result.release_block', {'resource_id': mesh['resource_id']})['released']
        finally:
            peer.stdin.close()
            assert peer.wait(timeout=15) == 0


def session_dir(ui, peer=None):
    sessions = [p for p in (ui.dest/'exchange').iterdir() if p != peer]
    assert len(sessions) == 1, sessions
    return sessions[0]


def reconnect(ui, peer, child=None):
    before = session_dir(ui, peer)
    history = ui.js("[...document.querySelectorAll('[data-job]')].map(b=>b.dataset.job)")
    form = ui.js("[grid(),text('.project'),[...document.querySelectorAll('.number input')].map(x=>x.value)]")
    kill_worker(ui.worker, ui.proc.pid, ui.dest)
    ui.until("button('重新连接')")
    message = ui.js("text('[role=alert]')")
    assert ui.js("!q('[data-job]')")
    assert '计算服务已' in message and before.is_dir()
    if child:
        wait(lambda: child not in processes())
    orphan_files = sorted(p.name for p in before.iterdir())
    ui.js("click('重新连接')")
    ui.until("button('开始计算')&&q('.plan svg')")
    assert ui.js("[grid(),text('.project'),[...document.querySelectorAll('.number input')].map(x=>x.value)]") == form
    old = ui.generation
    ui.generation = ui.js("rpc('connect',{}).then(s=>window.gen=s.generation)")
    ui.worker, = children(ui.proc.pid)
    ui.run = max((ui.dest/'runs').glob('*-' + str(ui.proc.pid)))
    ui.pids.add(ui.worker)
    assert ui.generation != old and not before.exists() and peer.is_dir()
    assert_error(ui, "rpc('job',{action:'status',generation:"+str(old)+"})", '断开')
    assert ui.js("!q('[data-job]')")
    for job in history:
        assert_error(ui, "rpc('describe',{id:'"+job+"'})", '本次会话')
        assert_error(ui, "rpc('show_files',{jobId:'"+job+"'})", '本次会话')
    return dict(message=message, form=form, orphan=orphan_files, generation=ui.generation,
                worker=ui.worker, retired=history)


def check_precision(ui):
    ui.js("q('.project>button').click()")
    ui.until("q('.menu button')")
    ui.js("document.querySelectorAll('.menu button')[3].click()")
    ui.until("text('footer').includes('92 × 14 × 10')&&q('.plan > svg')")
    ui.js('''window.ta=q('[aria-label="A 侧入口温度"]');ta.focus()''')
    raw = ui.js('ta.value')
    assert raw == '422.0583382933427' and ui.js("getComputedStyle(ta.nextElementSibling).display==='none'")
    ui.js('ta.blur()')
    assert ui.js('[ta.value,ta.title,ta.nextElementSibling.textContent]') == [raw, f'完整值 {raw} K', '422.06']
    ui.js("ta.focus();edit(ta,'420.125');ta.blur()")
    ui.until("ta.value==='420.125'&&text('footer').includes('420.13')&&button('开始计算')")
    ui.js("click('还原预设')")
    ui.until(f"ta.value==='{raw}'&&button('开始计算')")
    return dict(raw=raw, compact=ui.js('ta.nextElementSibling.textContent'))


def check_drawers(ui):
    rows = []
    ui.js("click('等轴');click('剖切')")
    ui.until("q('.scene[data-mode=\"2\"][data-ready=true]')", 60)
    for width, height in ((940, 610), (1119, 610), (1120, 610), (1161, 610), (1300, 760), (2560, 1369)):
        ui.js(dict(method='Emulation.setDeviceMetricsOverride', params=dict(width=width, height=height,
                                                                           deviceScaleFactor=1, mobile=False)))
        ui.until(f"innerWidth==={width}&&!!q('.history-trigger')==={str(width < 1120).lower()}")
        ui.js('new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true))))')
        assert ui.js('''(()=>{const frame=q('.scene-frame').getBoundingClientRect(),
          boxes=['.clip-controls','.gizmo','.scale'].map(s=>q('.scene-frame '+s).getBoundingClientRect()),
          tick=getComputedStyle(q('.scale span'));
          return !q('.scene-frame .hint,.scale > div > div')&&boxes[2].width===92&&
            tick.color==='rgb(15, 23, 42)'&&tick.fontSize==='12.5px'&&tick.fontWeight==='600'&&
            tick.fontFamily.includes('Segoe UI')&&tick.fontVariantNumeric==='tabular-nums'&&
            q('.gizmo-dial').offsetWidth===88&&q('.gizmo-dial').offsetHeight===88&&
            Math.abs(boxes[0].bottom-frame.bottom+(frame.width<920?46:10))<1&&
            Math.abs(boxes[0].left+boxes[0].right-frame.left-frame.right)<1&&
            boxes.every((a,i)=>boxes.slice(i+1).every(b=>a.right<=b.left||a.left>=b.right||a.bottom<=b.top||a.top>=b.bottom))})()''')
        canvas = ui.js("size('.surface canvas')[1]")
        rows.append(dict(width=width, height=height, canvas=canvas))
        if width >= 1120:
            assert ui.js("!!q('nav')&&!!q('aside')&&!q('.drawer')")
            continue
        assert canvas >= 890 and ui.js("!q('nav')&&!q('aside')")
        ui.js("hit('.surface canvas',.5,.5)")
        ui.until("q('.scale .pointer')&&!q('aside')")
        for trigger, target in [('.history-trigger', '.setup'), ('.status button', '.verdict'),
                                ('header>button:last-child', '.verdict')]:
            ui.js(f"q('{trigger}').focus();q('{trigger}').click()")
            ui.until(f"q('dialog:modal')&&document.activeElement===q('{target}')")
            assert ui.js("!!q('nav')!==!!q('aside')")
            if trigger == '.status button':
                assert ui.js("q('.scale .pointer').dataset.kelvin===q('.reading').dataset.exact")
                ui.js("q('.readings h3 button').click()")
                ui.until("!q('.pointer,.reading,.readings button,.surface .probe:not([hidden])')")
            for event in ('keyDown', 'keyUp'):
                ui.js(dict(method='Input.dispatchKeyEvent', params=dict(type=event, key='Escape', code='Escape',
                                                                        windowsVirtualKeyCode=27)))
            ui.until(f"!q('.drawer')&&document.activeElement===q('{trigger}')")
    ui.js(dict(method='Emulation.clearDeviceMetricsOverride', params={}))
    ui.js("click('外表面')")
    ui.until("q('.scene[data-mode=\"0\"][data-ready=true]')")
    return rows


def check_settings(ui):
    def key(name, code):
        for event in ('keyDown', 'keyUp'):
            ui.js(dict(method='Input.dispatchKeyEvent', params=dict(type=event, key=name, code=name,
                                                                    windowsVirtualKeyCode=code)))

    ui.js("q('.palette>button').click()")
    ui.until("document.activeElement===q('[aria-selected=true]')")
    for name, code, expected in [('End', 35, 'Inferno'), ('ArrowUp', 38, 'Plasma'), ('Home', 36, 'Turbo'),
                                 ('ArrowDown', 40, 'Coolwarm')]:
        key(name, code)
        ui.until(f"document.activeElement.dataset.colormap==='{expected}'")
    for _ in range(8):
        key('Tab', 9)
        assert ui.js("!!document.activeElement.closest('[role=dialog]')")
    key('Home', 36)
    assert ui.js("document.activeElement.ariaLabel==='端口标注'&&q('.palette>button').dataset.colormap==='Coolwarm'")
    key('Escape', 27)
    ui.until("!q('[role=dialog]')&&document.activeElement===q('.palette>button')")
    ui.js("q('aside button').click()")
    ui.until("!q('aside')")
    ui.js("q('.status button').click()")
    ui.until("document.activeElement===q('.verdict')")
    assert ui.js("!q('.scene-frame .hint,.readings button')")


def pause_resume(ui):
    ui.js("edit(q('[aria-label=\"A 侧入口温度\"]'), 415.375)")
    ui.until("text('footer').includes('415.38')&&button('开始计算')")
    child, pid = ui.solve()
    assert ui.js("q('[data-run]').disabled")
    assert_error(ui, "rpc('describe',{id:q('[data-run]').dataset.job})", '计算中')
    ui.js("click('暂停')")
    ui.until("button('恢复计算')", 45)
    state = json.loads((child/'terminal.json').read_text())
    assert state['state'] == 'paused' and pid not in processes()
    checkpoint = Path(state['outputs']['checkpoint'])
    assert checkpoint.resolve().is_relative_to(ui.run.resolve()) and checkpoint.is_file()
    away = checkpoint.with_suffix('.hold')
    checkpoint.rename(away)
    try:
        ui.js("click('恢复计算')")
        ui.until("button('恢复计算')&&q('[role=alert]')")
        error = ui.js("text('[role=alert]')")
        assert ui.js("rpc('job',{action:'status'}).then(s=>s.state)") == 'paused'
    finally:
        away.rename(checkpoint)
    ui.js("q('[data-run]').click()")
    ui.until("q('.plot canvas')&&text('header').includes('已暂停')")
    ui.js("click('算例')")
    ui.until("button('恢复计算')&&grid().join()==='48,24,24'")
    ui.js("click('恢复计算')")
    ui.until("q('.scene[data-ready=true]')", 90)
    job = ui.js("rpc('job',{action:'status'})")
    assert job['state'] == 'completed' and job['id'] != child.name
    final = ui.run/'jobs'/job['id']
    output = json.loads((final/'terminal.json').read_text())['outputs']
    assert json.loads((final/'job.json').read_text())['route'] == 'run.resume'
    wire = ui.js("rpc('describe',{id:q('[data-run]').dataset.job})")
    ui.js("rpc('fields',{id:'" + wire['descriptor']['resource_id'] + "',discard:true}).then(()=>true)")
    check_job_inlets(child / 'job.json', wire['inletsK'])
    assert wire['inletsK'] == [415.375, 322.0]
    ui.js("click('晶格')")
    ui.until("q('.scene[data-ready=true][data-mode=\\\"1\\\"]')&&q('[data-triangles]')")
    tri = ui.js("q('[data-triangles]').dataset.triangles")
    check_settings(ui)
    ui.js("click('外表面')")
    ui.until("q('.scene[data-mode=\\\"0\\\"][data-ready=true]')")
    return dict(paused=child.name, pid=pid, checkpointBytes=checkpoint.stat().st_size, failed=error,
                resumed=job['id'], outputs=output, triangles=tri, inletsK=wire['inletsK'])


def faults(ui, result):
    job = result['resumed']
    data = Path(result['outputs']['result'])
    metrics = Path(result['outputs']['metrics'])
    assert all(p.resolve().is_relative_to(ui.run.resolve()) for p in (data, metrics))
    desc = "rpc('describe',{id:'"+job+"'})"
    original = json.loads(metrics.read_text(encoding='utf8'))
    mismatched = metrics.read_bytes().replace(original['source_result_id'].encode(), str(uuid4()).encode())
    outcomes = {}
    for name, file, bad, expected in [('hdf5', data, b'truncated', 'result.invalid'),
                                       ('metrics', metrics, b'{', '指标文件无效'),
                                       ('identity', metrics, mismatched,
                                        'result.identity_mismatch')]:
        save = file.with_suffix('.hold')
        file.rename(save)
        try:
            file.write_bytes(bad)
            outcomes[name] = assert_error(ui, desc, expected)
        finally:
            save.replace(file)
        assert not list(session_dir(ui).glob('*.bin'))
    for kind in ('short', 'nan', 'valid'):
        info = ui.js(desc)['descriptor']
        assert info['result_id'] == original['source_result_id']
        key = info['resource_id']
        raw = session_dir(ui)/(key+'.bin')
        read = "rpc('fields',{id:'"+key+"',discard:false})"
        if kind == 'valid':
            outcomes['retryBytes'] = ui.js(read+'.then(a=>a.byteLength)')
            assert outcomes['retryBytes'] == info['byte_length']
        else:
            with raw.open('r+b') as f:
                if kind == 'short':
                    f.truncate(info['byte_length']-8)
                else:
                    f.seek(-8, 2)
                    f.write(struct.pack('<d', float('nan')))
            outcomes[kind] = assert_error(ui, read, '格式或身份不匹配')
        assert not raw.exists() and not list(session_dir(ui).glob('*.bin'))
    return outcomes


def matrix(dest):
    report = {'dest': str(dest), 'passed': False}
    ui = Desktop(dest)
    try:
        ui.start()
        ui.js("click('开始计算')")
        ui.until("q('.plot canvas')")
        first = ui.js("q('[data-run]').dataset.job")
        ui.js("click('算例')")
        ui.until("q('.plan svg')")
        report['precision'] = check_precision(ui)
        ui.air()
        report['resume'] = pause_resume(ui)
        print('Resume:', report['resume'], flush=True)
        report['drawers'] = check_drawers(ui)
        report['dpi'] = probe_dpi(ui)
        report['faults'] = faults(ui, report['resume'])
        print(report['faults'], flush=True)
        saved = Path(report['resume']['outputs']['result'])
        checksum = sha(saved)
        ui.js("click('算例')")
        ui.until("button('开始计算')&&q('.plan svg')")
        with peer_session(dest) as (peer, pid):
            ui.pids.add(pid)
            descriptor = ui.js("rpc('describe',{id:'"+report['resume']['resumed']+"'})")['descriptor']
            assert (session_dir(ui, peer)/(descriptor['resource_id']+'.bin')).exists()
            report['crashIdle'] = reconnect(ui, peer)
            assert report['crashIdle']['retired'] == [report['resume']['resumed'], first]
            child, pid = ui.solve()
            report['crashRunning'] = reconnect(ui, peer, pid)
            print('Reconnect:', report['crashIdle'], report['crashRunning'], flush=True)
        assert sha(saved) == checksum
        report['savedSha256'] = checksum
        child, pid = ui.solve()
        ui.js("click('取消')")
        ui.until("text('.status')==='已取消'")
        assert json.loads((child/'terminal.json').read_text())['state'] == 'cancelled' and pid not in processes()
        report['cancel'] = dict(job=child.name, pid=pid)
        report['close'] = ui.stop()
        ui.cleanup()
        ui = Desktop(dest)
        ui.start()
        ui.air()
        ui.solve()
        report['closeRunning'] = ui.stop(True)
        ui.cleanup()
        ui = Desktop(dest)
        ui.start()
        ui.air()
        ui.solve()
        tree = list(ui.pids)
        ui.proc.kill()
        ui.proc.wait(timeout=5)
        wait(lambda: not ui.pids.intersection(processes()), 5)
        orphan = session_dir(ui)
        ui.cleanup()
        ui = Desktop(dest)
        ui.start()
        assert not orphan.exists() and sha(saved) == checksum
        report['forceClose'] = dict(tree=tree, orphan=orphan.name, restart=ui.stop())
        report['passed'] = True
    finally:
        ui.cleanup()
        (REPORTS/'reliability.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    print('PASS', report['close'], report['closeRunning'], report['forceClose'])


if __name__ == '__main__':
    matrix(install('可靠性验收'))
