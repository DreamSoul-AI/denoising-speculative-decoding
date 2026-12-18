"""Limit the dev PR documentation pilot to reviewed Markdown inputs."""

import os
import re
import subprocess


DOCS = {
    'docs/README.md',
    'docs/研究方法 Research Method 去噪推测解码.md',
    'docs/记录 Records/研究记录 Research Record/2026-11-27 Input探测状态与四组方案.md',
}


def git(*args):
    return subprocess.check_output(['git', *args], timeout=30).decode('utf-8')


def docs_only(diff):
    if not diff or not diff.endswith('\0'):
        return False
    fields = diff[:-1].split('\0')
    if len(fields) % 2:
        return False
    return all(
        re.fullmatch(r':100644 100644 [0-9a-f]+ [0-9a-f]+ M', details)
        and path in DOCS
        for details, path in zip(fields[::2], fields[1::2])
    )


def scope(env):
    if (env.get('GITHUB_EVENT_NAME') != 'pull_request' or env.get('BASE_REF') != 'dev'
            or not env.get('GITHUB_REPOSITORY')
            or env.get('HEAD_REPOSITORY') != env['GITHUB_REPOSITORY']):
        return 'full'
    base, head = env.get('BASE_SHA', ''), env.get('HEAD_SHA', '')
    if not all(re.fullmatch(r'[0-9a-f]{40}', sha) for sha in (base, head)):
        return 'full'
    try:
        if git('rev-list', '--parents', '-n', '1', 'HEAD').split()[1:] != [base, head]:
            return 'full'
        args = ('diff', '--raw', '-z', '--no-renames')
        if all(docs_only(git(*args, revision)) for revision in (f'{base}...{head}', f'{base}..HEAD')):
            return 'docs'
    except (OSError, subprocess.SubprocessError, UnicodeError) as error:
        print(f'Unable to classify the PR diff. Running full CPU checks: {error!r}')
    return 'full'


if __name__ == '__main__':
    selected = scope(os.environ)
    print(f'CPU check scope: {selected}')
    with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as output:
        print(f'scope={selected}', file=output)
