// Writes src/live/forests.txt: which trees and bushes grow together, from the regions and habitats in TreeGen's
// catalogue. Each line: the name of a wood, its trees, a bar, its bushes.
//   node tools/forests.mjs <folder of TreeGen> src/live/forests.txt
import { writeFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'

const [folder, out] = process.argv.slice(2)
const { assetCatalog, countryCatalog } = await import(pathToFileURL(folder + '/src/index.js'))
const trees = assetCatalog.filter((s) => s.kind === 'tree')
const shrubs = assetCatalog.filter((s) => s.kind === 'shrub')

// The first landscape with one of a tree's habitats is its home. Two or more make it at home in several.
const landscapes = {
  'cool mountains': ['boreal', 'mountain', 'alpine', 'subalpine', 'montane', 'treeline', 'cloud', 'cloud-forest', 'mountain-forest', 'highland', 'andean'],
  rainforest: ['rainforest', 'tropical', 'humid', 'lowland', 'understory', 'canopy', 'gallery-forest', 'palm', 'intertidal'],
  'dry country': ['dry', 'savanna', 'desert', 'scrub', 'thorn-scrub', 'thorn', 'mediterranean', 'outback', 'cerrado', 'chaparral', 'rocky', 'oasis', 'steppe'],
  'river woods': ['riparian', 'wetland', 'floodplain', 'riverbank', 'swamp', 'bog', 'stream', 'river', 'moist'],
  woodland: ['woodland', 'temperate', 'forest', 'coastal', 'subtropical', 'edge', 'seasonal', 'upland'],
  orchards: ['orchard', 'garden', 'urban', 'farmland', 'hedgerow', 'plantation', 'parkland'],
}
const continents = ['north-america', 'south-america', 'asia', 'oceania', 'africa', 'europe']
const places = [...Object.keys(countryCatalog).map((key) => [key, countryCatalog[key].label]), ['japan', 'Japan'], ['new-zealand', 'New Zealand'], ['california', 'California'], ['michigan', 'Michigan']]
const forests = []
const add = (place, label, list) => {
  for (const [landscape, habitats] of Object.entries(landscapes)) {
    const members = list.filter((t) => t.regions.includes(place) && t.habitats.some((h) => habitats.includes(h)))
    // Neighbours of one wood are of similar height: sorted by it, then cut into woods of about ten kinds.
    members.sort((a, b) => a.height - b.height || a.id - b.id)
    const woods = Math.floor(members.length / 9) || (members.length >= 5 ? 1 : 0)
    const low = shrubs.filter((t) => t.regions.includes(place) && t.habitats.some((h) => habitats.includes(h)))
    const some = low.length ? low : shrubs.filter((t) => t.regions.includes(place))
    for (let k = 0; k < woods; k++)
      forests.push({ name: `${label}, ${landscape}`, members: members.filter((_, i) => i % woods === k), shrubs: some.filter((_, i) => i % woods === k % some.length) })
  }
}
for (const [place, label] of new Map(places)) add(place, label, trees)
// Trees of other countries grow with those of their continent, so that every kind has a place.
const named = new Set(forests.flatMap((f) => f.members))
for (const place of continents) add(place, { 'north-america': 'North America', 'south-america': 'South America', asia: 'Asia', oceania: 'Oceania', africa: 'Africa', europe: 'Europe' }[place], trees.filter((t) => !named.has(t)))
const placed = new Set(forests.flatMap((f) => f.members))
const rest = trees.filter((t) => !placed.has(t)).sort((a, b) => a.height - b.height)
for (let k = 0; k < Math.ceil(rest.length / 10); k++) forests.push({ name: 'Arboretum', members: rest.filter((_, i) => i % Math.ceil(rest.length / 10) === k) })
// Bushes that have no wood yet go, in turn, to the woods with the fewest.
for (const shrub of shrubs.filter((s) => !forests.some((f) => f.shrubs?.includes(s)))) {
  const homes = forests.filter((f) => f.members.some((t) => t.habitats.some((h) => shrub.habitats.includes(h))))
  const wood = (homes.length ? homes : forests).reduce((a, b) => ((a.shrubs?.length ?? 0) <= (b.shrubs?.length ?? 0) ? a : b))
  ;(wood.shrubs ??= []).push(shrub)
}
writeFileSync(out, forests.map((f) => [f.name, ...f.members.map((t) => t.name), '|', ...(f.shrubs ?? []).map((t) => t.name)].join('\t')).join('\n') + '\n')
console.log(`${forests.length} forests of ${new Set(forests.flatMap((f) => f.members)).size} kinds of trees, ${(forests.reduce((n, f) => n + f.members.length, 0) / forests.length).toFixed(1)} kinds each, ${new Set(forests.flatMap((f) => f.shrubs ?? [])).size} kinds of bushes`)
