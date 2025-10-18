#!/usr/bin/env python3
"""
Generate interactive HTML dashboards for database features.

Usage:
  python -m src.data_management.visualize_features --category plie
  python src/data_management/visualize_features.py --category plie

Adds more categories over time (rpn, binning, dominance, signals, advanced).
"""
from __future__ import annotations

import argparse
from typing import Optional, List, Tuple
import os
from datetime import datetime

from .config_manager import ConfigManager
from .database_manager import DatabaseManager
from .feature_visualization.plie_visualizer import PLIEVisualizer
from .feature_visualization.rpn_visualizer import create_rpn_visualizer
from .feature_visualization.binning_visualizer import create_binning_visualizer
from .feature_visualization.dominance_visualizer import create_dominance_visualizer
from .feature_visualization.signals_visualizer import create_signals_visualizer
from .feature_visualization.advanced_visualizer import create_advanced_visualizer
from .feature_visualization.absorption_visualizer import AbsorptionVisualizer


def run_plie(
    cm: Optional[ConfigManager] = None,
    db: Optional[DatabaseManager] = None,
    source_table: str = 'btc_plie',
) -> str:
    viz = PLIEVisualizer(db_manager=db, config_manager=cm, source_table=source_table)
    return viz.run()


def main() -> int:
    parser = argparse.ArgumentParser(description='Generate feature visualization dashboards from DB')
    parser.add_argument('--category', type=str, default='plie',
                        help='Feature category to visualize (plie, rpn, binning, dominance, signals, advanced, absorption, all)')
    parser.add_argument('--source-table', type=str, default='btc_plie',
                        help='Override PLIE source table (useful for testing databases)')
    args = parser.parse_args()

    cm = ConfigManager()
    try:
        cm.update_from_env()
    except Exception:
        pass
    db = DatabaseManager(cm.get_database_config())

    category = args.category.lower()
    if category == 'plie':
        out = run_plie(cm, db, source_table=args.source_table)
        print(out)
        return 0
    elif category == 'rpn':
        viz = create_rpn_visualizer(db_manager=db, config_manager=cm)
        print(viz.run())
        return 0
    elif category == 'binning':
        viz = create_binning_visualizer(db_manager=db, config_manager=cm)
        print(viz.run())
        return 0
    elif category == 'dominance':
        viz = create_dominance_visualizer(db_manager=db, config_manager=cm)
        print(viz.run())
        return 0
    elif category == 'signals':
        viz = create_signals_visualizer(db_manager=db, config_manager=cm)
        print(viz.run())
        return 0
    elif category == 'advanced':
        viz = create_advanced_visualizer(db_manager=db, config_manager=cm)
        print(viz.run())
        return 0
    elif category == 'absorption':
        viz = AbsorptionVisualizer(db_manager=db, config_manager=cm)
        print(viz.run())
        return 0
    elif category == 'all':
        # Generate all dashboards and an index page linking to them
        outs: List[Tuple[str, str]] = []
        outs.append((
            'PLIE',
            run_plie(cm, db, source_table=args.source_table)
        ))
        outs.append((
            'RPN',
            create_rpn_visualizer(db_manager=db, config_manager=cm).run()
        ))
        outs.append((
            'Binning',
            create_binning_visualizer(db_manager=db, config_manager=cm).run()
        ))
        outs.append((
            'Dominance',
            create_dominance_visualizer(db_manager=db, config_manager=cm).run()
        ))
        outs.append((
            'Signals',
            create_signals_visualizer(db_manager=db, config_manager=cm).run()
        ))
        outs.append((
            'Advanced',
            create_advanced_visualizer(db_manager=db, config_manager=cm).run()
        ))
        outs.append((
            'Absorption Ratio',
            AbsorptionVisualizer(db_manager=db, config_manager=cm).run()
        ))

        # Build index.html in the same output directory
        out_dir = os.path.dirname(outs[0][1]) if outs else os.path.join(os.path.dirname(__file__), 'feature_visualization', 'visualization_outputs')
        index_path = os.path.join(out_dir, 'index.html')

        def rel(p: str) -> str:
            return os.path.basename(p)

        cards_html = []
        for name, path in outs:
            try:
                mtime = datetime.fromtimestamp(os.path.getmtime(path)).strftime('%Y-%m-%d %H:%M:%S')
            except Exception:
                mtime = 'Unknown'
            cards_html.append(f"""
            <a class="card" href="{rel(path)}">
              <div class="card-title">{name}</div>
              <div class="card-sub">Last updated: {mtime}</div>
            </a>
            """)

        html = f"""
        <!DOCTYPE html>
        <html lang="en">
          <head>
            <meta charset="utf-8" />
            <meta name="viewport" content="width=device-width, initial-scale=1" />
            <title>BTC Feature Dashboards</title>
            <style>
              :root {{
                --bg: #0a0a0a; --surface: #1a1a1a; --text: #ffffff; --muted: #b0b0b0; --grid: #333333;
                --primary: #00d4ff; --secondary: #ffd700; --accent: #7c4dff;
              }}
              body {{ margin: 0; padding: 24px; background: var(--bg); color: var(--text); font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; }}
              h1 {{
                text-align: center; margin: 0 0 8px 0; font-size: 28px; font-weight: 800;
                background: linear-gradient(135deg, var(--primary), var(--secondary));
                -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
              }}
              .subtitle {{ text-align: center; color: var(--muted); margin: 0 0 24px 0; }}
              .grid {{
                max-width: 1200px; margin: 0 auto; display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
                gap: 16px;
              }}
              .card {{
                display: block; padding: 18px; border: 1px solid var(--grid); border-radius: 12px; background: var(--surface);
                text-decoration: none; color: var(--text); transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
              }}
              .card:hover {{ transform: translateY(-2px); border-color: var(--primary); box-shadow: 0 10px 24px rgba(0, 212, 255, 0.15); }}
              .card-title {{ font-size: 18px; font-weight: 700; margin-bottom: 6px; }}
              .card-sub {{ font-size: 12px; color: var(--muted); }}
              .footer {{ text-align: center; color: var(--muted); margin-top: 28px; font-size: 12px; }}
            </style>
          </head>
          <body>
            <h1>BTC Feature Dashboards</h1>
            <p class="subtitle">Dark, interactive dashboards generated from the live PostgreSQL database</p>
            <div class="grid">
              {''.join(cards_html)}
            </div>
            <div class="footer">Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
          </body>
        </html>
        """

        os.makedirs(out_dir, exist_ok=True)
        with open(index_path, 'w', encoding='utf-8') as f:
            f.write(html)
        print('\n'.join([p for _, p in outs] + [index_path]))
        return 0
    else:
        print(f"Category '{category}' not recognized. Try one of: plie, rpn, binning, dominance, signals, advanced, absorption, all")
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
