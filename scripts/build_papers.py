"""Build both six-page IEEE PDFs from one source, checking for identity leaks."""
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper'


def anonymize(source):
    text = re.sub(r'\\author\{.*?(?=\\maketitle)', lambda _: '\\author{Anonymous Authors}\n',
                  source, flags=re.S)
    text = text.replace('A Paired Audit of IaCBench', 'A Paired Audit of Infrastructure Generation')
    text = text.replace('In IaCBench,', 'In the archive,')
    text = text.replace('The IaCBench preprint', 'The earlier preprint')
    text = text.replace('Tarun Tiwari coauthored that study.', 'The studies share authorship.')
    text = text.replace('64cf601', 'A').replace('5692533', 'B')
    for key, description in {
        'prior': 'Earlier benchmark study, identifying details withheld for review.',
        'repo': 'Companion archive, identifying details withheld for review.',
    }.items():
        prefix = r'\bibitem{' + key + '} '
        text = re.sub(re.escape(prefix) + '.*', lambda _: prefix + description, text)
    return text


def main():
    source = (PAPER / 'audit.tex').read_text()
    with tempfile.TemporaryDirectory() as d:
        for name, text in [('audit', source), ('anonymous', anonymize(source))]:
            path = Path(d) / (name + '.tex')
            path.write_text(text)
            subprocess.run(['tectonic', '-X', 'compile', str(path), '--outdir', d], check=True)
            pdf = path.with_suffix('.pdf')
            info = subprocess.check_output(['pdfinfo', pdf], text=True)
            body = subprocess.check_output(['pdftotext', pdf, '-'], text=True)
            if not re.search(r'Pages:\s+6\b', info) or '??' in body:
                raise ValueError('Check page count and references in ' + name)
            if name == 'anonymous' and re.search(
                r'Tarun|Tiwari|Amol|Kandurwar|Gupta|Palo Alto|Santa Clara|InfraAgent|IaCBench|'
                r'6829506|github\.com|64cf601|5692533', text + info + body, re.I
            ):
                raise ValueError('Identity marker in anonymous version')
        for name in ('audit.pdf', 'anonymous.pdf'):
            (PAPER / name).write_bytes((Path(d) / name).read_bytes())


if __name__ == '__main__':
    main()
