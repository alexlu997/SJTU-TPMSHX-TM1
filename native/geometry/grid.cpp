#include "tpmshx/grid.hpp"
#include "tpmshx/ports.hpp"
#include "tpmshx/finite_volume.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <stdexcept>
#include <utility>

namespace tpmshx::grid {
namespace {
Values cumulative(const Values& values) {
    Values edges(values.size()+1,0.);
    for (std::size_t i=0;i<values.size();++i) edges[i+1]=edges[i]+values[i];
    return edges;
}
std::int64_t round_even(double value) {
    const double magnitude=std::abs(value);
    if (!std::isfinite(value)) throw std::invalid_argument("cannot round a nonfinite grid allocation");
    if (magnitude>=static_cast<double>(std::numeric_limits<std::int64_t>::max()))
        throw std::overflow_error("grid allocation is outside int64");
    double integral=std::floor(magnitude),fraction=magnitude-integral;
    if (fraction>.5 || (fraction==.5 && std::fmod(integral,2.)!=0.)) ++integral;
    return static_cast<std::int64_t>(std::copysign(integral,value));
}
std::pair<double,double> window(const End& end,bool second,double length,const char* label) {
    const auto center=second?end.center2:end.center;
    const auto width=second?end.width2:end.width;
    if (!center && !width) return {length/2.,length};
    if (!center || !width) throw std::invalid_argument(std::string(label)+" centre and width must be set together");
    return {*center,*width};
}
std::pair<double,double> edges(double center,double width) {
    const double half=width/2.;
    return {center-half,center+half};
}
std::pair<double,double> first_edges(const End& end) {
    if (!end.center || !end.width) throw std::invalid_argument("first-cross-axis centre and width are required");
    return edges(*end.center,*end.width);
}
bool any(const Values& values) {
    return std::any_of(values.begin(),values.end(),[](double value){return value!=0.;});
}
}  // namespace

double divide(double a,double b) {
    if (b==0.) throw ZeroDivision();
    return a/b;
}

bool port_window_within(double cross_length,double center,double width) {
    return !(center-width/2.<0. || cross_length<center+width/2.);
}

Values segment_lengths(const Values& bounds) {
    Values values;
    for (std::size_t i=0;i+1<bounds.size();++i) values.push_back(bounds[i+1]-bounds[i]);
    return values;
}
double python_sum(const Values& values) {
    // Python 3.12 float sum uses this compensated summation.
    double sum=0.,correction=0.;
    for (const double x:values) {
        const double next=sum+x;
        correction+=std::abs(sum)>=std::abs(x)?(sum-next)+x:(x-next)+sum;
        sum=next;
    }
    if (correction!=0. && std::isfinite(correction)) sum+=correction;
    return sum;
}
std::vector<std::uint8_t> aligned_filter(double length,const Values& points) {
    const double epsilon=length*.001,upper=length-epsilon;
    std::vector<std::uint8_t> result;
    for (auto point:points) result.push_back(epsilon<point && point<upper);
    return result;
}
Values uniform(std::size_t count,double length) {
    return Values(count,divide(length,static_cast<double>(count)));
}
Aligned aligned(std::size_t count,const Values& bounds) {
    if (bounds.size()<2) throw std::invalid_argument("aligned grid input needs both domain endpoints");
    Aligned output;output.total=0.;
    if (bounds.size()==2) {output.widths=uniform(count,bounds.back());return output;}
    const auto segments=bounds.size()-1;
    if (count<2*segments)
        throw std::invalid_argument("Increase N to at least "+std::to_string(2*segments)+" to align all segments");
    output.lengths=segment_lengths(bounds);output.total=python_sum(output.lengths);
    std::int64_t used=0;
    for (auto length:output.lengths) {
        const double scaled=divide(static_cast<double>(count)*length,output.total);
        output.counts.push_back(std::max<std::int64_t>(2,round_even(scaled)));used+=output.counts.back();
    }
    output.counts.back()+=static_cast<std::int64_t>(count)-used;
    if (output.counts.back()<2) {
        auto deficit=2-output.counts.back();output.counts.back()=2;
        while (deficit) {
            const auto largest=std::max_element(output.counts.begin(),output.counts.end()-1);
            const auto borrowed=std::min(deficit,*largest-2);
            if (!borrowed) throw std::logic_error("grid allocation cannot borrow a cell");
            *largest-=borrowed;deficit-=borrowed;
        }
    }
    double position=0.;output.widths.reserve(count);
    for (std::size_t i=0;i<segments;++i) {
        const double dx=(bounds[i+1]-bounds[i])/static_cast<double>(output.counts[i]);
        for (std::int64_t j=0;j<output.counts[i]-1;++j) {output.widths.push_back(dx);position+=dx;}
        const double last=bounds[i+1]-position;
        output.widths.push_back(last);position+=last;
    }
    return output;
}

namespace {
Values fixed_port_x(const Values& lengths,const std::vector<Port>& ports,
                    std::size_t count,const PortSegments& cells) {
    // Only one side can have partial ports. Both windows must span the other axis.
    const double length=lengths[0];
    Values bounds;
    for (const auto& port:ports) {
        if (!port.active || port.direction<0 || port.direction>5)
            throw std::invalid_argument("The fixed port grid needs valid 3D ports");
        const auto axes=axis_map(port.direction);
        const double first=lengths[axes[0]],second=lengths[axes[2]];
        const auto rect=rectangles(port,second);
        if (rect[2]!=0. || rect[3]!=second || rect[6]!=0. || rect[7]!=second)
            throw std::invalid_argument("The fixed port grid needs full second spans");
        if (rect[0]==0. && rect[1]==first && rect[4]==0. && rect[5]==first) continue;
        if (axes[0]!=0 || !bounds.empty())
            throw std::invalid_argument("Only one side can have partial ports, along x");
        const auto left=rect[0]<rect[4]?0:4;
        const auto right=4-left;
        bounds={0.,rect[left],rect[left+1],rect[right],rect[right+1],length};
    }
    if (bounds.empty())
        throw std::invalid_argument("The fixed port grid needs two separate x windows");
    // Apply the port-edge clearance to all five intervals, including the gap.
    for (const double span:segment_lengths(bounds))
        if (!(span>.001*length))
            throw std::invalid_argument("Each fixed x segment must exceed 0.1% of the domain length");
    std::size_t remaining=count;
    for (const auto n:cells) {
        if (n<2 || n>remaining)
            throw std::invalid_argument("Each segment needs at least two cells within the axis total");
        remaining-=n;
    }
    if (remaining) throw std::invalid_argument("Segment counts must sum to the axis total");
    Values widths;
    widths.reserve(count);
    double position=0.;
    for (std::size_t i=0;i<cells.size();++i) {
        const double dx=(bounds[i+1]-bounds[i])/static_cast<double>(cells[i]);
        if (!(dx>0.)) throw std::invalid_argument("Segment boundaries must increase");
        for (std::size_t j=1;j<cells[i];++j) {
            widths.push_back(dx);
            position+=dx;
        }
        // Close each interval at the port edge in the same sum order as the masks.
        const double last=bounds[i+1]-position;
        if (!(last>0.)) throw std::invalid_argument("The last cell needs a positive width");
        widths.push_back(last);
        position+=last;
    }
    return widths;
}
}  // namespace

std::array<Values,3> fixed_port_grid(const Values& lengths,const std::array<std::size_t,3>& counts,
    const std::vector<Port>& ports,const PortSegments& x_cells,std::size_t max_cells) {
    if (lengths.size()!=3 || ports.size()!=2 ||
        std::any_of(lengths.begin(),lengths.end(),[](double h){return !std::isfinite(h) || h<=0.;}))
        throw std::invalid_argument("The fixed port grid needs three positive lengths and two ports");
    // Check the cap before allocation and avoid overflow in the count product.
    for (auto n:counts) {
        if (!n || n>max_cells) throw std::invalid_argument("Invalid fixed grid count or exceeded 3D cell cap");
        max_cells/=n;
    }
    return {fixed_port_x(lengths,ports,counts[0],x_cells),
            uniform(counts[1],lengths[1]),uniform(counts[2],lengths[2])};
}

Values cumulative_widths(ArrayView<const double> widths) {
    Values edges(widths.size+1,0.);
    for (std::size_t i=0;i<widths.size;++i) edges[i+1]=edges[i]+widths[i];
    return edges;
}

Values breaks_2d(const Values& lengths,const std::vector<Port>& ports,std::size_t axis) {
    if (lengths.size()!=2 || axis>1) throw std::invalid_argument("2D grid needs two domain lengths");
    Values result;
    for (const auto& port:ports) if (port.active && (port.direction==0 || port.direction==1?1u:0u)==axis)
        for (const auto& end:port.ends) {
            const auto pair=first_edges(end);
            if (lengths[axis]*.001<pair.first) result.push_back(pair.first);
            if (pair.second<lengths[axis]*.999) result.push_back(pair.second);
        }
    return result;
}
std::array<std::size_t,3> suggest_grid(const Values& lengths,double diameter,std::size_t budget,
                                     std::array<std::size_t,3> minimum) {
    if (lengths.size()!=3) throw std::invalid_argument("grid suggestion needs three domain lengths");
    const auto product=[](const auto& values) {
        std::size_t result=1;
        for (auto value:values) {
            if (value && result>std::numeric_limits<std::size_t>::max()/value)
                throw std::overflow_error("grid count product is outside size_t");
            result*=value;
        }
        return result;
    };
    if (budget<product(minimum)) throw std::invalid_argument("grid budget is below the required minimum");
    std::array<std::size_t,3> counts{};
    for (std::size_t axis=0;axis<3;++axis) {
        const double spacing=(axis? .5:1.)*diameter;
        counts[axis]=std::max(minimum[axis],static_cast<std::size_t>(std::max<std::int64_t>(0,round_even(divide(lengths[axis],spacing)))));
    }
    while (product(counts)>budget) {
        std::size_t axis=0;
        for (std::size_t i=1;i<3;++i)
            if (static_cast<double>(counts[i])/minimum[i]>static_cast<double>(counts[axis])/minimum[axis]) axis=i;
        counts[axis]=std::max(minimum[axis],static_cast<std::size_t>(static_cast<double>(counts[axis])*.8));
    }
    return counts;
}
std::array<std::int32_t,7> axis_map(std::int32_t direction) {
    if (direction==0 || direction==1) return {1,0,2,1,0,2,direction==1?1:0};
    if (direction==2 || direction==3) return {0,1,2,0,1,2,direction==3?1:0};
    return {0,2,1,0,2,1,direction==5?1:0};
}

Values rectangles(const Port& port,double cross2_length) {
    Values output;
    for (std::size_t end=0;end<2;++end) {
        const auto first=first_edges(port.ends[end]);
        const auto second=window(port.ends[end],true,cross2_length,end?"out second-cross-axis":"in second-cross-axis");
        const auto range=edges(second.first,second.second);
        output.insert(output.end(),{first.first,first.second,range.first,range.second});
    }
    return output;
}
Values port_overlap(const Values& widths,double lower,double upper,bool staggered) {
    return tpmshx::port_overlap_1d_unchecked({widths.data(),widths.size()},lower,upper,staggered);
}
std::array<Values,2> port_fractions(const Values& widths,double lower,double upper,bool uniform_profile) {
    auto result=tpmshx::port_fractions_1d_unchecked({widths.data(),widths.size()},lower,upper,uniform_profile);
    return {std::move(result.first),std::move(result.second)};
}
std::array<Values,2> partial_masks(const Port& port,const Values& cross1,const Values* cross2,std::size_t n_cross2) {
    std::array<Values,2> first,second,output;
    for (std::size_t i=0;i<2;++i) {
        const auto range=first_edges(port.ends[i]);first[i]=port_overlap(cross1,range.first,range.second);
    }
    if (!any(first[0]) || !any(first[1])) throw std::invalid_argument("Inlet / outlet range (cross1) resolves to zero cells.");
    for (std::size_t i=0;i<2;++i) {
        const auto& end=port.ends[i];
        if (end.center2.has_value()!=end.width2.has_value())
            throw std::invalid_argument(std::string(i?"out":"in")+" second-cross-axis centre and width must be set together");
        if (!end.center2 || !cross2) second[i]=Values(n_cross2,1.);
        else {
            const auto range=edges(*end.center2,*end.width2);second[i]=port_overlap(*cross2,range.first,range.second);
            if (!any(second[i])) throw std::invalid_argument("Inlet / outlet range (cross2) resolves to zero cells.");
        }
        for (double a:first[i]) for (double b:second[i]) output[i].push_back(a*b);
    }
    return output;
}

Values continuous_centres(std::size_t count,double length,const Values* widths) {
    if (!count) throw std::invalid_argument("grid counts must be positive integers");
    Values output(count);
    if (!widths) {
        const double step=divide(length,static_cast<double>(count));
        for (std::size_t i=0;i<count;++i) output[i]=(static_cast<double>(i)+.5)*step;
    } else {
        if (widths->size()!=count || std::any_of(widths->begin(),widths->end(),[](double x){return !std::isfinite(x) || x<=0.;}))
            throw std::invalid_argument("cell widths must be finite, positive and cover the field domain");
        // The original np.isclose coverage gate stays in Python configuration validation.
        const auto cumulative_edges=cumulative(*widths);
        for (std::size_t i=0;i<count;++i) output[i]=.5*(cumulative_edges[i]+cumulative_edges[i+1]);
    }
    return output;
}
Values sigmoid_centres(std::size_t count,double length,const Values* widths) {
    Values output(widths?widths->size():count);
    if (!widths) {
        if (!count) throw std::domain_error("float division by zero");
        const double start=.5/static_cast<double>(count),stop=1.-.5/static_cast<double>(count);
        if (count==1) {output[0]=start;return output;}
        const double step=(stop-start)/static_cast<double>(count-1);
        for (std::size_t i=0;i<count;++i) output[i]=static_cast<double>(i)*step+start;
        output.back()=stop;
    } else {
        // Array arithmetic keeps IEEE results for a zero length.
        const auto cumulative_edges=cumulative(*widths);
        for (std::size_t i=0;i<widths->size();++i)
            output[i]=(cumulative_edges[i+1]-(*widths)[i]/2.)/length;
    }
    return output;
}
std::array<double,2> adaptive_grid(const Values& lengths,double diameter,double alpha) {
    if (lengths.size()!=2) throw std::invalid_argument("adaptive grid needs two domain lengths");
    const double spacing=alpha*diameter;
    std::array<double,2> result;
    for (std::size_t i=0;i<2;++i) {
        const double value=divide(lengths[i],spacing);
        if (!std::isfinite(value)) {result[i]=value;continue;}
        const double magnitude=std::abs(value);
        double rounded=std::floor(magnitude);
        const double fraction=magnitude-rounded;
        if (fraction>.5 || (fraction==.5 && std::fmod(rounded,2.)!=0.)) ++rounded;
        result[i]=std::max(i==0?20.:10.,std::copysign(rounded,value));
    }
    return result;
}
}  // namespace tpmshx::grid
