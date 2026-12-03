"""Search and verify papers through free public APIs (arXiv, Semantic Scholar, OpenAlex). Standard library only.

  python3 papers.py search "QUERY" [--source arxiv|s2|openalex|all] [--since 2024] [--limit 10] [--cat cs.CL,cs.LG,cs.SE,cs.AI]
  python3 papers.py get ARXIV_ID_OR_DOI      # full abstract and metadata, to verify a paper before citing it

Queries carry topic words only: never put a person's name, email or project name in them.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = {'User-Agent': 'devobot-scout/0.1 (research script)'}
ATOM = {'a': 'http://www.w3.org/2005/Atom', 'arxiv': 'http://arxiv.org/schemas/atom'}


def fetch(url, tries=4):
    """GET with backoff: Semantic Scholar answers 429 to keyless clients in bursts."""
    delay = 3
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return r.read().decode('utf-8', 'replace')
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < tries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    return ''


def clean(text):
    return re.sub(r'\s+', ' ', text or '').strip()


def arxiv(query, since, limit, cats):
    q = ' AND '.join(f'all:"{w}"' if ' ' in w else f'all:{w}' for w in split_terms(query))
    if cats:
        q = f'({q}) AND (' + ' OR '.join(f'cat:{c}' for c in cats) + ')'
    if since:
        q += f' AND submittedDate:[{since}01010000 TO 209912312359]'
    url = 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode(
        {'search_query': q, 'start': 0, 'max_results': limit, 'sortBy': 'relevance'})
    root = ET.fromstring(fetch(url))
    out = []
    for e in root.findall('a:entry', ATOM):
        aid = e.find('a:id', ATOM).text.rsplit('/abs/', 1)[-1]
        out.append({
            'source': 'arxiv', 'id': 'arXiv:' + re.sub(r'v\d+$', '', aid),
            'date': e.find('a:published', ATOM).text[:10],
            'title': clean(e.find('a:title', ATOM).text),
            'authors': [clean(a.find('a:name', ATOM).text) for a in e.findall('a:author', ATOM)],
            'venue': clean(getattr(e.find('arxiv:journal_ref', ATOM), 'text', '')),
            'cites': None, 'url': 'https://arxiv.org/abs/' + re.sub(r'v\d+$', '', aid),
            'abstract': clean(e.find('a:summary', ATOM).text),
        })
    return out


def s2(query, since, limit, cats):
    params = {'query': query, 'limit': limit,
              'fields': 'title,year,venue,citationCount,externalIds,url,abstract,authors,publicationDate'}
    if since:
        params['year'] = f'{since}-'
    data = json.loads(fetch('https://api.semanticscholar.org/graph/v1/paper/search?' + urllib.parse.urlencode(params)))
    out = []
    for p in data.get('data', []):
        ext = p.get('externalIds') or {}
        pid = 'arXiv:' + ext['ArXiv'] if ext.get('ArXiv') else ('doi:' + ext['DOI'] if ext.get('DOI') else 's2:' + p['paperId'])
        out.append({'source': 's2', 'id': pid, 'date': p.get('publicationDate') or str(p.get('year') or ''),
                    'title': clean(p.get('title')), 'authors': [a.get('name', '') for a in p.get('authors') or []],
                    'venue': p.get('venue') or '', 'cites': p.get('citationCount'), 'url': p.get('url') or '',
                    'abstract': clean(p.get('abstract'))})
    return out


def openalex(query, since, limit, cats):
    params = {'search': query, 'per-page': limit,
              'select': 'id,doi,title,publication_date,cited_by_count,authorships,primary_location,abstract_inverted_index'}
    if since:
        params['filter'] = f'from_publication_date:{since}-01-01'
    data = json.loads(fetch('https://api.openalex.org/works?' + urllib.parse.urlencode(params)))
    out = []
    for w in data.get('results', []):
        inv = w.get('abstract_inverted_index') or {}
        words = sorted((i, word) for word, idx in inv.items() for i in idx)
        loc = (w.get('primary_location') or {}).get('source') or {}
        out.append({'source': 'openalex', 'id': ('doi:' + w['doi'].split('doi.org/')[-1]) if w.get('doi') else w['id'],
                    'date': w.get('publication_date') or '', 'title': clean(w.get('title')),
                    'authors': [a['author']['display_name'] for a in w.get('authorships') or []],
                    'venue': loc.get('display_name') or '', 'cites': w.get('cited_by_count'),
                    'url': w.get('doi') or w['id'], 'abstract': ' '.join(x for _, x in words)})
    return out


def split_terms(query):
    """Quoted phrases stay together: 'agent "tool calls" SWE-bench' -> ['agent', 'tool calls', 'SWE-bench']."""
    return [a or b for a, b in re.findall(r'"([^"]+)"|(\S+)', query)]


def show(papers, width=300):
    seen = set()
    for p in papers:
        key = re.sub(r'\W+', '', p['title'].lower())[:80]
        if key in seen:
            continue
        seen.add(key)
        authors = ', '.join(p['authors'][:3]) + (' et al.' if len(p['authors']) > 3 else '')
        extra = ' | '.join(x for x in (p['venue'], f"{p['cites']} cites" if p['cites'] is not None else '') if x)
        print(f"[{p['source']}] {p['id']}  {p['date']}  {p['title']}")
        print(f"    {authors}{'  | ' + extra if extra else ''}")
        print(f"    {p['url']}")
        if p['abstract']:
            print(f"    {p['abstract'][:width]}{'...' if len(p['abstract']) > width else ''}")


def get(ident):
    ident = ident.strip()
    m = re.match(r'(?:arxiv:)?(\d{4}\.\d{4,5})(v\d+)?$', ident, re.I)
    if m:
        root = ET.fromstring(fetch('https://export.arxiv.org/api/query?' + urllib.parse.urlencode({'id_list': m.group(1)})))
        entries = root.findall('a:entry', ATOM)
        if not entries or entries[0].find('a:title', ATOM) is None:
            sys.exit(f'not found on arXiv: {ident}')
        e = entries[0]
        print('title:   ', clean(e.find('a:title', ATOM).text))
        print('authors: ', ', '.join(clean(a.find('a:name', ATOM).text) for a in e.findall('a:author', ATOM)))
        print('date:    ', e.find('a:published', ATOM).text[:10], '| updated', e.find('a:updated', ATOM).text[:10])
        print('url:     ', 'https://arxiv.org/abs/' + m.group(1))
        cats = [c.get('term') for c in e.findall('a:category', ATOM)]
        print('cats:    ', ', '.join(cats))
        print('abstract:', clean(e.find('a:summary', ATOM).text))
        return
    doi = re.sub(r'^(doi:|https?://doi\.org/)', '', ident, flags=re.I)
    w = json.loads(fetch('https://api.openalex.org/works/doi:' + urllib.parse.quote(doi)))
    inv = w.get('abstract_inverted_index') or {}
    print('title:   ', clean(w.get('title')))
    print('authors: ', ', '.join(a['author']['display_name'] for a in w.get('authorships') or []))
    print('date:    ', w.get('publication_date'), '| cites', w.get('cited_by_count'))
    print('url:     ', w.get('doi'))
    print('abstract:', ' '.join(x for _, x in sorted((i, word) for word, idx in inv.items() for i in idx)) or '(none in OpenAlex)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('search')
    s.add_argument('query')
    s.add_argument('--source', default='all', choices=['arxiv', 's2', 'openalex', 'all'])
    s.add_argument('--since', type=int)
    s.add_argument('--limit', type=int, default=8)
    s.add_argument('--cat', default='', help='arXiv categories, comma separated, e.g. cs.CL,cs.LG,cs.SE,cs.AI')
    g = sub.add_parser('get')
    g.add_argument('ident')
    a = ap.parse_args()
    if a.cmd == 'get':
        get(a.ident)
        return
    cats = [c for c in a.cat.split(',') if c]
    sources = {'arxiv': arxiv, 's2': s2, 'openalex': openalex}
    for name in (sources if a.source == 'all' else [a.source]):
        try:
            show(sources[name](a.query, a.since, a.limit, cats))
        except Exception as e:
            print(f'[{name}] failed: {type(e).__name__}: {str(e)[:200]}', file=sys.stderr)
        if a.source == 'all':
            time.sleep(1)


if __name__ == '__main__':
    main()
