import {useState} from 'react'
import {ArrowDown,ArrowUp,ArrowUpDown,Search} from 'lucide-react'
import {Button} from './ui/button'

const columns=[
  ['metric','Metric'],
  ['average','Average'],
  ['min','Min'],
  ['max','Max'],
  ['std','Std dev'],
  ['p50','P50'],
  ['p95','P95'],
  ['p99','P99'],
  ['jitter','Jitter (P95−P50)'],
] as const

type Column=typeof columns[number][0]
type Statistic=Partial<Record<Exclude<Column,'metric'>,number|null>>
type Props={
  stats:Record<string,Statistic>
  formatValue:(value:unknown,digits:number)=>string
}

function normalize(text:string){
  return text.toLowerCase().replace(/[\s_]+/g,' ').trim()
}

export function MetricDistribution({stats,formatValue}:Props){
  const [query,setQuery]=useState('')
  const [column,setColumn]=useState<Column>('average')
  const [ascending,setAscending]=useState(false)
  const DirectionIcon=ascending?ArrowUp:ArrowDown

  function sortBy(key:Column){
    setAscending(key===column?!ascending:key==='metric')
    setColumn(key)
  }

  const search=normalize(query)
  const rows=Object.entries(stats).filter(([name])=>normalize(name).includes(search))
  rows.sort(([nameA,a],[nameB,b])=>{
    const byName=normalize(nameA).localeCompare(normalize(nameB))
    const direction=ascending?1:-1
    if(column==='metric')return byName*direction
    const left=a[column],right=b[column]
    const hasLeft=typeof left==='number'&&Number.isFinite(left)
    const hasRight=typeof right==='number'&&Number.isFinite(right)
    if(hasLeft&&hasRight)return (left-right)*direction||byName
    if(hasLeft===hasRight)return byName
    return hasLeft?-1:1
  })

  return <section className="panel metric-distribution">
    <h2>Latency & speed distribution</h2>
    <p>Application measurements begin at local frame reception and separate queue wait from pacing sleep. Camera-to-application latency: N/A.</p>
    <div className="metric-toolbar">
      <label className="metric-search">
        <Search size={16} aria-hidden="true"/>
        <input type="search" aria-label="Tìm metric" placeholder="Tìm metric…" value={query}
          onChange={event=>setQuery(event.target.value)}/>
      </label>
      <div className="metric-order">
        <select aria-label="Sắp xếp theo" value={column} onChange={event=>sortBy(event.target.value as Column)}>
          {columns.map(([key,label])=><option key={key} value={key}>{label}</option>)}
        </select>
        <Button type="button" variant="outline" onClick={()=>sortBy(column)} title="Đổi thứ tự sắp xếp">
          <DirectionIcon size={16} aria-hidden="true"/>{ascending?'Tăng dần':'Giảm dần'}
        </Button>
      </div>
    </div>
    <div className="table-wrap">
      <table>
        <thead><tr>
          {columns.map(([key,label])=><th key={key} scope="col"
            aria-sort={column===key?(ascending?'ascending':'descending'):undefined}>
            <button type="button" onClick={()=>sortBy(key)}>
              {label}{column===key?<DirectionIcon size={15} aria-hidden="true"/>:<ArrowUpDown size={14} aria-hidden="true"/>}
            </button>
          </th>)}
        </tr></thead>
        <tbody>
          {rows.map(([name,values])=><tr key={name}>
            {columns.map(([key])=><td key={key}>
              {key==='metric'?name.replaceAll('_',' '):formatValue(values[key],2)}
            </td>)}
          </tr>)}
        </tbody>
      </table>
    </div>
    {!rows.length&&<div className="empty" role="status">{search?'Không tìm thấy metric phù hợp.':'Chưa có số liệu đo.'}</div>}
  </section>
}
