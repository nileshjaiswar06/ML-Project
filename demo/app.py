import streamlit as st
from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import io
import os


def load_processed(processed_dir=Path('data/processed')):
	p = Path(processed_dir)
	interaction = None
	try:
		from scipy import sparse
		interaction = sparse.load_npz(p / 'interaction.npz')
	except Exception:
		interaction = None
	user_map = json.load(open(p / 'user_index.json', 'r'))
	movie_map = json.load(open(p / 'movie_index.json', 'r'))
	items = pd.read_csv(p / 'items_processed.csv')
	return interaction, user_map, movie_map, items


def available_models(processed_dir=Path('data/processed')):
	p = Path(processed_dir)
	models = {}
	for f in p.glob('scores_*.npz'):
		name = f.stem.replace('scores_', '')
		models[name] = f
	return models


def load_scores_for_model(processed_dir, model_name):
	p = Path(processed_dir)
	score_file = p / f'scores_{model_name}.npz'
	if not score_file.exists():
		return None
	data = np.load(score_file)
	return data['scores']


def load_topk_for_model(processed_dir, model_name):
	p = Path(processed_dir)
	topk_file = p / f'topk_{model_name}.npz'
	if not topk_file.exists():
		return None
	return np.load(topk_file)['topk']


def sampled_heatmap(scores, sample_users=200, sample_movies=200, seed=42):
	rng = np.random.default_rng(seed)
	n_users, n_movies = scores.shape
	su = rng.choice(n_users, size=min(sample_users, n_users), replace=False)
	sm = rng.choice(n_movies, size=min(sample_movies, n_movies), replace=False)
	sub = scores[np.ix_(su, sm)]
	return sub, su, sm


def main():
	st.set_page_config(layout='wide', page_title='Movie Recommendation Demo')
	st.title('Movie Recommendation Demo')

	processed_dir = Path('data/processed')
	interaction, user_map, movie_map, items = load_processed(processed_dir)
	models = available_models(processed_dir)

	# user-friendly display names for models
	model_display = {
		'popularity': 'Popularity (global mean)',
		'content': 'Content-based (TF-IDF + genres)',
		'item_knn': 'Item-based k-NN',
		'user_knn': 'User-based k-NN',
		'svd_50': 'Matrix Factorization (SVD, k=50)',
		'svd_20': 'Matrix Factorization (SVD, k=20)'
	}
	def pretty_name(key):
		return model_display.get(key, str(key).replace('_', ' ').title())
	if not models:
		st.warning('No score files found in data/processed. Run the runners first.')
		return

	# Sidebar controls
	st.sidebar.header('Controls')
	model_name = st.sidebar.selectbox('Choose model', options=sorted(models.keys()), format_func=lambda k: pretty_name(k))
	compare = st.sidebar.checkbox('Compare two models', value=False)
	model_name_b = None
	if compare:
		# exclude the already-selected model from Model B choices to avoid duplicate selection
		other_choices = [m for m in sorted(models.keys()) if m != model_name]
		if not other_choices:
			st.sidebar.warning('No other models available to compare with the selected model.')
			# disable compare mode since there is no alternate model
			compare = False
		else:
			model_name_b = st.sidebar.selectbox('Model B', options=other_choices, index=0, format_func=lambda k: pretty_name(k))

	# display names for UI (keeps keys for file access)
	displayA = pretty_name(model_name)
	displayB = pretty_name(model_name_b) if model_name_b else None

	# allow user selection by original user_id
	user_ids = sorted(int(k) for k in user_map.keys())
	sel_user = st.sidebar.selectbox('Select user id', options=user_ids)
	user_idx = int(user_map[str(sel_user)]) if str(sel_user) in user_map else int(user_map.get(sel_user, 0))

	k = st.sidebar.slider('Top-k', min_value=5, max_value=20, value=10)

	# genre filter (optional)
	genre_cols = [c for c in items.columns if c.startswith('genre_')]
	selected_genres = st.sidebar.multiselect('Filter by genre (optional)', options=genre_cols)

	scores = load_scores_for_model(processed_dir, model_name)
	topk = load_topk_for_model(processed_dir, model_name)
	scores_b = load_scores_for_model(processed_dir, model_name_b) if model_name_b else None
	topk_b = load_topk_for_model(processed_dir, model_name_b) if model_name_b else None

	def get_topk_for_user(scores_arr, topk_arr, items_df, user_idx_local, kk, genre_mask=None):
		# Returns (indices, DataFrame)
		n_users, n_movies = scores_arr.shape
		if genre_mask is None:
			mask = np.ones(n_movies, dtype=bool)
		else:
			mask = np.asarray(genre_mask, dtype=bool)

		if topk_arr is not None:
			# filter precomputed topk by mask
			cand = [int(i) for i in topk_arr[user_idx_local] if mask[int(i)]]
			if len(cand) >= kk:
				sel = cand[:kk]
			else:
				# need to compute additional from scores
				row = np.array(scores_arr[user_idx_local])
				row[~mask] = -np.inf
				sel = list(cand)
				remaining = [int(i) for i in np.argsort(-row) if int(i) not in sel]
				sel.extend(remaining[: max(0, kk - len(sel))])
		else:
			row = np.array(scores_arr[user_idx_local])
			row[~mask] = -np.inf
			sel = [int(i) for i in np.argsort(-row)[:kk]]

		titles = items_df['title'].iloc[sel].values
		preds = [float(scores_arr[user_idx_local, i]) for i in sel]
		df_out = pd.DataFrame({'rank': np.arange(1, len(sel)+1), 'movie_title': titles, 'predicted_score': preds})
		return sel, df_out

	# build genre mask from selected_genres (OR semantics)
	if selected_genres and len(selected_genres) > 0:
		# selected_genres contains column names like 'genre_Action'
		mask_series = items[selected_genres].any(axis=1)
		genre_mask = mask_series.values
	else:
		genre_mask = None

	# show heatmaps and top-k; support comparison if requested
	if compare and scores_b is not None:
		# Titles row (keeps titles aligned)
		title_col_a, title_col_b = st.columns([1, 1])
		title_col_a.subheader(f'Score matrix (sampled) — {displayA}')
		title_col_b.subheader(f'Score matrix (sampled) — {displayB}')

		# Figures row (both heatmaps placed side-by-side with identical sizing)
		fig_col_a, fig_col_b = st.columns([1, 1])
		with fig_col_a:
			if scores is None:
				st.info('Score matrix not available for this model')
			else:
				sub, su, sm = sampled_heatmap(scores, sample_users=120, sample_movies=120)
				fig = px.imshow(sub, color_continuous_scale='viridis')
				fig.update_traces(showscale=False)
				fig.update_layout(height=420, margin=dict(l=8, r=8, t=20, b=8))
				fig.update_xaxes(showticklabels=False)
				fig.update_yaxes(showticklabels=False)
				st.plotly_chart(fig, use_container_width=True, key=f"heatmap_{model_name}")

		with fig_col_b:
			if scores_b is None:
				st.info('Score matrix not available for model B')
			else:
				sub_b, su_b, sm_b = sampled_heatmap(scores_b, sample_users=120, sample_movies=120)
				figb = px.imshow(sub_b, color_continuous_scale='viridis')
				figb.update_traces(showscale=False)
				figb.update_layout(height=420, margin=dict(l=8, r=8, t=20, b=8))
				figb.update_xaxes(showticklabels=False)
				figb.update_yaxes(showticklabels=False)
				st.plotly_chart(figb, use_container_width=True, key=f"heatmap_{model_name_b}")

		# Top-k row (aligned under their respective heatmaps)
		top_col_a, top_col_b = st.columns([1, 1])
		with top_col_a:
			st.subheader(f'Top-{k} recommendations for user {sel_user} ({displayA})')
			if scores is None:
				st.write('No recommendations available')
			else:
				sel_idx, df_top = get_topk_for_user(scores, topk, items, user_idx, k, genre_mask)
				st.table(df_top)
				csv = df_top.to_csv(index=False).encode('utf-8')
				st.download_button('Download top-k (A)', data=csv, file_name=f'topk_user_{sel_user}_{model_name}.csv')

		with top_col_b:
			st.subheader(f'Top-{k} recommendations for user {sel_user} ({displayB})')
			if scores_b is None:
				st.write('No recommendations available')
			else:
				sel_idx_b, df_top_b = get_topk_for_user(scores_b, topk_b, items, user_idx, k, genre_mask)
				st.table(df_top_b)
				csvb = df_top_b.to_csv(index=False).encode('utf-8')
				st.download_button('Download top-k (B)', data=csvb, file_name=f'topk_user_{sel_user}_{model_name_b}.csv')

		# optional comparison diff heatmap
		try:
			if scores is not None and scores_b is not None:
				st.markdown('---')
				st.subheader('Difference heatmap (A - B) on sampled users/movies')
				# align shapes
				min_users = min(scores.shape[0], scores_b.shape[0])
				min_movies = min(scores.shape[1], scores_b.shape[1])
				diff = (scores[:min_users, :min_movies] - scores_b[:min_users, :min_movies])
				subd, su_d, sm_d = sampled_heatmap(diff, sample_users=200, sample_movies=200)
				figd = px.imshow(subd, color_continuous_scale='RdBu', zmin=-np.nanmax(np.abs(subd)), zmax=np.nanmax(np.abs(subd)))
				# hide the built-in Plotly colorbar so the right-side legend is the only explanatory element
				figd.update_traces(showscale=False)
				# set a compact size so the heatmap fits neatly inside the left column and between guides
				figd.update_layout(height=420, margin=dict(l=8, r=8, t=20, b=8))
				figd.update_xaxes(showticklabels=False)
				figd.update_yaxes(showticklabels=False)

				# layout: left = heatmap (~70%), right = legend / explanation (~30%)
				left_col, right_col = st.columns([7, 3])
				with left_col:
					# keep container width to allow Plotly to use available space; height set above
					st.plotly_chart(figd, use_container_width=True, key=f"diff_{model_name}_{model_name_b}")

				with right_col:
					heading_html = f"<h3 style='font-size:18px;margin-bottom:6px'>How to read this heatmap</h3>"
					st.markdown(heading_html, unsafe_allow_html=True)
					# build an HTML legend with colored swatches; font-size aligned for readability
					legend_html = f"""
					<div style='line-height:1.5;font-size:14px;color:#ddd'>
						<div style='display:flex;align-items:center;margin-bottom:10px'>
							<div style='width:22px;height:22px;background:#ffffff;border:1px solid #ccc;margin-right:10px'></div>
							<div><strong>White cells</strong><br/>Models agree — similar scores (e.g. both {displayA} and {displayB} predict ~4.5).</div>
						</div>
						<div style='display:flex;align-items:center;margin-bottom:10px'>
							<div style='width:22px;height:22px;background:#2b83ba;border:1px solid #1f5f8a;margin-right:10px'></div>
							<div><strong>Blue cells</strong><br/>{displayB} > {displayA} (Model B predicts higher). Example: {displayA}≈2.0, {displayB}≈4.5.</div>
						</div>
						<div style='display:flex;align-items:center;margin-bottom:10px'>
							<div style='width:22px;height:22px;background:#d7191c;border:1px solid #8f120f;margin-right:10px'></div>
							<div><strong>Red cells</strong><br/>{displayA} > {displayB} (Model A predicts higher). Example: {displayA}≈4.5, {displayB}≈2.0.</div>
						</div>
						<div style='margin-top:8px;color:#bbb;font-size:12px'>Color intensity shows magnitude (darker = larger difference).</div>
					</div>
					"""
					st.markdown(legend_html, unsafe_allow_html=True)

				# Comparison lists: common vs unique (based on Top-k 'k' from controls)
				try:
					# get top-k lists (use get_topk_for_user helper)
					sel_A, df_A_full = get_topk_for_user(scores, topk, items, user_idx, k, genre_mask)
					sel_B, df_B_full = get_topk_for_user(scores_b, topk_b, items, user_idx, k, genre_mask)

					# preserve ranking order from the top-k lists
					setB = set(sel_B)
					setA = set(sel_A)
					common = [i for i in sel_A if i in setB]
					onlyA = [i for i in sel_A if i not in setB]
					onlyB = [i for i in sel_B if i not in setA]

					optA = f'Common (in both top-{k})'
					optB = f'Unique to {displayA} (in top-{k} of A but not B)'
					optC = f'Unique to {displayB} (in top-{k} of B but not A)'
					choice = st.selectbox('Show:', options=[optA, optB, optC], key=f'compare_list_{model_name}_{model_name_b}')

					# reverse mapping from internal movie index -> original movie id
					try:
						rev_movie_map = {int(v): int(k) for k, v in movie_map.items()}
					except Exception:
						rev_movie_map = {}

					def build_comp_df(indices):
						rows = []
						for pos, idx in enumerate(indices, start=1):
							title = items['title'].iloc[int(idx)]
							scoreA = float(scores[user_idx, int(idx)]) if scores is not None else None
							scoreB = float(scores_b[user_idx, int(idx)]) if scores_b is not None else None
							orig_id = rev_movie_map.get(int(idx), None)
							rows.append({'rank': pos, 'movie_index': int(idx), 'movie_id': orig_id, 'title': title, f'score_{model_name}': scoreA, f'score_{model_name_b}': scoreB})
						return pd.DataFrame(rows)

					if choice == optA:
						df_show = build_comp_df(common)
					elif choice == optB:
						df_show = build_comp_df(onlyA)
					else:
						df_show = build_comp_df(onlyB)

					st.subheader('Comparison list')
					if df_show.empty:
						st.write('No movies to show for this selection.')
					else:
						st.dataframe(df_show)
				except Exception:
					# if anything fails, silently continue (we've already shown heatmap)
					pass
		except Exception:
			pass

	else:
		# single-model view: larger heatmap area on the left, compact legend on the right
		left_col, right_col = st.columns([7, 3])
		with left_col:
			st.subheader(f'Score matrix (sampled) — {model_name}')
			if scores is None:
				st.info('Score matrix not available for this model')
			else:
				sub, su, sm = sampled_heatmap(scores, sample_users=200, sample_movies=200)
				fig = px.imshow(sub, color_continuous_scale='viridis')
				fig.update_traces(showscale=False)
				fig.update_layout(height=420, margin=dict(l=8, r=8, t=20, b=8), xaxis_title='Sampled movies', yaxis_title='Sampled users')
				fig.update_xaxes(showticklabels=False)
				fig.update_yaxes(showticklabels=False)
				st.plotly_chart(fig, use_container_width=True, key=f"heatmap_{model_name}")

			st.subheader(f'Top-{k} recommendations for user {sel_user} ({model_name})')
			if scores is None:
				st.write('No recommendations available')
			else:
				sel_idx, df_top = get_topk_for_user(scores, topk, items, user_idx, k, genre_mask)
				st.table(df_top)
				csv = df_top.to_csv(index=False).encode('utf-8')
				st.download_button('Download top-k', data=csv, file_name=f'topk_user_{sel_user}_{model_name}.csv')

		with right_col:
			# intentionally left blank: detailed legend removed from single-model panel per user request
			st.empty()

		# list available model files for user's reference
		st.markdown('---')
		st.write('Model files found:')
		for mkey in sorted(models.keys()):
			st.write(f'- {mkey} — {pretty_name(mkey)}')

	# Evaluation panel (if evaluation table exists)
	eval_path = Path('reports/figures/evaluation_table.csv')
	if eval_path.exists():
		st.markdown('---')
		st.header('Evaluation results')
		# human-readable metric guide for the evaluation panel
		metric_guide_html = '''
		<div style="font-size:14px;line-height:1.5">
		<h4 style="margin-bottom:6px">Metric guide</h4>
		<table style="width:100%;border-collapse:collapse">
		<thead>
		<tr style="text-align:left;color:#ddd">
		<th style="padding:6px;border-bottom:1px solid #444">Metric</th>
		<th style="padding:6px;border-bottom:1px solid #444">What it measures</th>
		<th style="padding:6px;border-bottom:1px solid #444">What's better</th>
		</tr>
		</thead>
		<tbody>
		<tr><td style="padding:6px;border-bottom:1px solid #333"><strong>RMSE</strong></td><td style="padding:6px;border-bottom:1px solid #333">How far off predicted ratings are (root mean squared error)</td><td style="padding:6px;border-bottom:1px solid #333">Lower is better</td></tr>
		<tr><td style="padding:6px;border-bottom:1px solid #333"><strong>MAE</strong></td><td style="padding:6px;border-bottom:1px solid #333">Average absolute error in rating predictions</td><td style="padding:6px;border-bottom:1px solid #333">Lower is better</td></tr>
		<tr><td style="padding:6px;border-bottom:1px solid #333"><strong>precision@10</strong></td><td style="padding:6px;border-bottom:1px solid #333">Fraction of top-10 recommended movies that are relevant</td><td style="padding:6px;border-bottom:1px solid #333">Higher is better</td></tr>
		<tr><td style="padding:6px;border-bottom:1px solid #333"><strong>recall@10</strong></td><td style="padding:6px;border-bottom:1px solid #333">Fraction of the user's relevant movies recovered in the top-10</td><td style="padding:6px;border-bottom:1px solid #333">Higher is better</td></tr>
		<tr><td style="padding:6px;border-bottom:1px solid #333"><strong>coverage</strong></td><td style="padding:6px;border-bottom:1px solid #333">Fraction of all items ever recommended across users (how broad the recommendations are)</td><td style="padding:6px;border-bottom:1px solid #333">Higher is usually better (more diverse recommendations)</td></tr>
		</tbody>
		</table>
		<div style="margin-top:8px;color:#bbb;font-size:12px">Tip: RMSE/MAE are for rating prediction quality; precision/recall/coverage evaluate top-k recommendation usefulness.</div>
		</div>
		'''
		st.markdown(metric_guide_html, unsafe_allow_html=True)
		try:
			ev = pd.read_csv(eval_path)
			# normalize common metric column names so the UI options match the CSV
			col_map = {}
			if 'prec@10' in ev.columns:
				col_map['prec@10'] = 'precision_at_10'
			if 'rec@10' in ev.columns:
				col_map['rec@10'] = 'recall_at_10'
			# apply renaming (only for display; keep original ev intact if needed)
			if col_map:
				ev = ev.rename(columns=col_map)
			st.dataframe(ev)
			# small bar chart of a chosen metric — include normalized names
			metric_options = ['rmse', 'mae', 'precision_at_10', 'recall_at_10']
			# filter options to those actually present in the CSV
			metric_options = [m for m in metric_options if m in ev.columns]
			if not metric_options:
				st.write('No known evaluation metrics found in the evaluation table.')
			else:
				metric = st.selectbox('Metric to plot', options=metric_options, index=0)
				figm = px.bar(ev, x='model', y=metric, title=f'{metric} by model')
				st.plotly_chart(figm, use_container_width=True, key=f"eval_{metric}")
		except Exception:
			st.write('Failed to load evaluation table')


if __name__ == '__main__':
	main()
