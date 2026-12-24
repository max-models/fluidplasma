// @ts-check
// The shared max-models docs setup (@max-models/maxpages): served at
// https://max-models.github.io/fluidplasma/, with math, the API reference and a link check.
import { defineDocs } from '@max-models/maxpages';

export default defineDocs({
	repo: 'fluidplasma',
	title: 'fluidplasma',
	description: 'Plasma fluid models on patchwork meshes: drift fluids, MHD, RF fields and the gas coupling.',
	pythonPackage: 'fluidplasma',
	// the method cards: a Numerics section with the overview (numerics/index.mdx) and one page per
	// module, in the order of the model, and a Numerics section on each method's API page
	methodcard: {
		pages: true,
		index: false,
		labels: {
			'fluidplasma.spoke_sputtering': 'Spoke sputtering',
			'fluidplasma.fluid1d': 'Fluid 1D',
			'fluidplasma.magnetron1d': 'Magnetron 1D',
			'fluidplasma.spatial.grid': 'Cell grid',
			'fluidplasma.spatial.fluid': 'Plasma fluid',
			'fluidplasma.spatial.inductive': 'Inductive field 2D',
			'fluidplasma.spatial.edges': 'Edge grid',
			'fluidplasma.spatial.cutcell': 'Cut cells',
			'fluidplasma.spatial.inductive3d': 'Inductive field 3D',
			'fluidplasma.spatial.iterative': 'Iterative solver',
			'fluidplasma.spatial.coupling': 'Field and plasma',
			'fluidplasma.spatial.neutrals': 'Neutral gas 2D',
			'fluidplasma.driftfluid2d': 'Drift fluid 2D',
			'fluidplasma.driftfluid3d': 'Drift fluid 3D',
			'fluidplasma.dispersion': 'Local dispersion',
			'fluidplasma.dispersion.eigenmodes': 'Nonlocal eigenmodes',
			'fluidplasma.gas_coupling': 'Gas and drift fluid',
			'fluidplasma.sputter_wind': 'Sputter wind',
			'fluidplasma.transport': 'Transport budget',
		},
	},
	nav: [
		{ label: 'Getting started', link: '/getting-started/installation/' },
		{ label: 'Tutorials', link: '/tutorials/' },
		{ label: 'Full examples', link: '/full-examples/' },
		{ label: 'Numerics', link: '/numerics/' },
		{ label: 'Profiling', link: '/profiling/' },
		{ label: 'Development', link: '/development/docs/' },
		{ label: 'API', link: '/api/fluidplasma/' },
	],
	sidebar: [
		{
			label: 'Getting started',
			items: [
				{ label: 'Installation', slug: 'getting-started/installation' },
				{ label: 'Quickstart', slug: 'getting-started/quickstart' },
				{ label: 'Live demo', slug: 'getting-started/live-demo' },
			],
		},
		{
			label: 'Tutorials',
			items: [{ autogenerate: { directory: 'tutorials' } }],
		},
		{
			label: 'Full examples',
			items: [{ autogenerate: { directory: 'full-examples' } }],
		},
		{
			label: 'Profiling',
			// written by `make profiling` (scope-profiler site) from profiling/profiling.yaml
			items: [{ autogenerate: { directory: 'profiling', collapsed: true } }],
		},
		{
			label: 'Development',
			items: [
				{ label: 'Building the docs', slug: 'development/docs' },
				{ label: 'Publishing', slug: 'development/publishing' },
				{ label: '3D field discretisation', slug: 'development/field-3d' },
			],
		},
	],
});
