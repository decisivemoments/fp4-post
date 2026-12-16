import os


def modes():
    bands = ('L0-4','L5-11','L12-19','L20-27','L2mlp')
    if os.environ.get('BRANCH_PROBE')=='1':
        return ('dense','saved','W16','V16','R16','V16:down','R16:down','V16:gate','R16:gate',
                'V16:L2mlp','R16:L2mlp',*(f'{k}:{b}' for k in ('W16','X16') for b in bands))
    return ('dense','saved','g4',*bands,'X16','W16')
