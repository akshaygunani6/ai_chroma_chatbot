"""
Questions that PASTE CODE.

Live failure: a user pasted a `next.config.js` and asked how to speed up their
site. Three separate defects fired at once:

  * `next.config.js` parsed as the domain `next.co` — the TLD pattern had no
    right-hand boundary, so `co` matched inside `config`;
  * `hostname: '**.megawecare.com'` INSIDE that config triggered site mode, so
    the pipeline crawled a pharmaceutical marketing site and cited its product
    pages as sources for a webpack question;
  * nothing searched for Next.js, so the advice came from memory and was partly
    backwards — recommending the deprecated `domains` list *instead of*
    `remotePatterns`, and HTTP/2 Server Push, removed from Chrome in 2022.
"""
import pytest

from scoring import (extract_urls, looks_like_code, code_spans, strip_code,
                     code_technologies)


NEXT_CONFIG = """const withNextIntl = require('next-intl/plugin')('./i18n/routing.js');
const withBundleAnalyzer = require('@next/bundle-analyzer')({ enabled: true });
const nextConfig = {
  reactStrictMode: true, output: 'standalone', compress: true,
  images: { remotePatterns: [ { protocol: 'https', hostname: '**.megawecare.com' },
    { protocol: 'https', hostname: 'img.youtube.com' } ] },
};
module.exports = withBundleAnalyzer(withNextIntl(nextConfig));
this is my next.config.js what should i do to improve website speed and performance"""


# --- The TLD boundary bug -------------------------------------------------
# `co` matched inside `config`. The blast radius was far wider than filenames:
# any dotted ordinary word could become a crawl target.

@pytest.mark.parametrize("text", [
    "next.config.js",
    "webpack.dev.js",
    "vite.config.ts",
    "total.income rose sharply",
    "x.commerce platform",
    "my.india is nice",
    "test.development branch",
    "the main.application entry point",
])
def test_a_tld_inside_a_word_is_not_a_domain(text):
    assert extract_urls(text) == []


@pytest.mark.parametrize("text,expected", [
    ("see example.com now", "https://example.com"),
    ("read https://shop.example.in/x", "https://shop.example.in/x"),
    ("visit www.example.org for details", "https://www.example.org"),
])
def test_real_domains_still_extract(text, expected):
    """The guards must not disarm the feature they protect (invariant 35)."""
    assert expected in extract_urls(text)


# --- A hostname inside code is data, not a destination --------------------

def test_hostnames_inside_pasted_code_do_not_trigger_site_mode():
    assert extract_urls(NEXT_CONFIG) == []


def test_a_url_in_prose_alongside_code_still_counts():
    mixed = ("Here is my config:\n```\n"
             "images: { remotePatterns: [{ hostname: 'cdn.internal.com' }] }\n```\n"
             "Also please review https://example.org/pricing")
    assert extract_urls(mixed) == ["https://example.org/pricing"]


def test_skip_code_can_be_turned_off():
    assert extract_urls(NEXT_CONFIG, skip_code=False)


def test_code_is_recognised_fenced_and_unfenced():
    assert looks_like_code(NEXT_CONFIG)
    assert looks_like_code("```\nconst x = 1;\nfoo();\nbar();\n```")


def test_prose_is_not_mistaken_for_code():
    assert not looks_like_code("how can we improve website speed and performance")
    assert not looks_like_code("what is the dosage of Zyntrix 400")


def test_code_spans_cover_the_config_body():
    spans = code_spans(NEXT_CONFIG)
    assert spans
    covered = "".join(NEXT_CONFIG[a:b] for a, b in spans)
    assert "megawecare.com" in covered
    assert "improve website speed" not in covered


# --- The question is the prose; the code is context -----------------------

def test_the_question_survives_code_stripping():
    prose = strip_code(NEXT_CONFIG)
    assert "improve website speed and performance" in prose
    assert "reactStrictMode" not in prose
    assert "megawecare" not in prose


def test_a_message_that_is_only_code_still_yields_a_query():
    """Falls back rather than returning nothing to retrieve on."""
    assert strip_code("const a = 1;\nfoo();\nbar();\n").strip()


def test_strip_code_leaves_plain_prose_alone():
    q = "how can we improve website speed"
    assert strip_code(q) == q


# --- What to search for ---------------------------------------------------

def test_dependencies_and_config_filename_are_detected():
    techs = [t.lower() for t in code_technologies(NEXT_CONFIG)]
    assert "next" in techs           # from next.config.js
    assert "next-intl" in techs      # from require('next-intl/plugin')


def test_a_package_subpath_is_reduced_to_its_root():
    assert code_technologies("require('next-intl/plugin')") == ["next-intl"]


def test_a_scoped_package_keeps_its_scope():
    assert code_technologies("require('@tanstack/react-query')") == ["@tanstack/react-query"]


def test_relative_imports_name_no_technology():
    assert code_technologies("require('./i18n/routing.js')") == []
    assert code_technologies("from '../utils/helpers'") == []


def test_python_imports_are_detected_too():
    techs = code_technologies("import requests\nfrom fastapi import FastAPI\napp = FastAPI()")
    assert "requests" in techs and "fastapi" in techs


def test_no_code_means_no_technologies():
    assert code_technologies("how do i make my website faster") == []


def test_the_config_filename_is_the_primary_technology():
    """
    Ordered config-file-first on purpose: only the FIRST entry is added to the
    search query, and it must be the framework rather than a plugin. Prepending
    `next-intl` to a performance question returned a localization tutorial as
    the top result.
    """
    techs = code_technologies(NEXT_CONFIG)
    assert techs[0].lower() == "next"


def test_dependencies_are_still_reported_after_the_framework():
    techs = [t.lower() for t in code_technologies(NEXT_CONFIG)]
    assert techs.index("next") < techs.index("next-intl")


# --- JSX / markup ---------------------------------------------------------
# Second escape of the same bug: a config object literal was handled, then
# `src="https://cdn.example.com/pixel.js"` in JSX walked straight past it,
# because markup uses `=` where an object uses `:`. The span approach is also
# fragile — a run of CONSECUTIVE code-looking lines breaks on the first line
# that does not match, and markup produces those constantly.

APP_JSX = '''import '@/styles/main.scss';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import dynamic from 'next/dynamic';
import { SessionProvider as NextAuthProvider } from 'next-auth/react';
import { ToastContainer } from 'react-toastify';
import Script from 'next/script';
export default function App({ Component, pageProps }) {
  return (
    <QueryClientProvider client={queryClient}>
      <Layout session={session}>
        <Script
          id="poptin-pixel"
          src="https://cdn.popt.in/pixel.js?id=3602d62d31f7f"
          strategy="afterInteractive"
        />
        <Script
          id="iframe-resizer"
          src="https://cdnjs.cloudflare.com/ajax/libs/iframe-resizer/4.3.2/iframeResizer.min.js"
          strategy="lazyOnload"
        />
      </Layout>
    </QueryClientProvider>
  );
}
in next js 14 pages router what we does to optimize this code _app.js'''


def test_script_src_urls_in_jsx_do_not_trigger_site_mode():
    assert extract_urls(APP_JSX) == []


def test_a_quoted_url_is_a_string_literal_not_a_destination():
    """The signal that survives when line-shape detection fails."""
    assert extract_urls('const a = 1;\nfoo();\nsrc="https://cdn.example.com/x.js"') == []


def test_jsx_question_still_finds_its_prose():
    prose = strip_code(APP_JSX)
    assert "optimize this code" in prose
    assert "QueryClientProvider" not in prose


def test_the_framework_outranks_a_single_use_library():
    """
    Only the FIRST technology reaches the search query, so this order decides
    what gets searched. A framework is imported from repeatedly
    (`next/dynamic`, `next/script`); a utility appears once.
    """
    assert code_technologies(APP_JSX)[0].lower() == "next"


def test_a_path_alias_is_not_a_package():
    """`@/styles/main.scss` is a bundler alias with an empty scope."""
    assert code_technologies("import '@/styles/main.scss';") == []
    assert "@/styles" not in code_technologies(APP_JSX)


def test_a_js_default_import_does_not_yield_the_local_variable():
    """`import dynamic from 'next/dynamic'` names `next`, not `dynamic`."""
    techs = [t.lower() for t in code_technologies("import dynamic from 'next/dynamic';")]
    assert techs == ["next"]


def test_a_real_scoped_package_survives():
    assert code_technologies("import { x } from '@tanstack/react-query';") == \
        ["@tanstack/react-query"]
