#pragma once

// Included after the native categorical types and exact U192 arithmetic.
// Legality, stable score ordering and canonical category order have one owner
// in the enclosing kernel. This is their common conditional probability law.
namespace semantic_conditional_policy {

__device__ bool prepare_conditional_cell(
        const float* row,const uint32_t* sorted,uint32_t count,uint8_t* active_sets,
        Receipt& result,float& maximum,U192& g,U192& active_sum,
        semantic_graph::NativeWorkTally* work) {
    if(!count)return false;
    result.legal_count=count;
    maximum=row[sorted[0]];
    g=U192{};
    active_sum=U192{};
    if(count==1) {
        result.choice=sorted[0];
        result.p.w[0]=result.q.w[0]=result.factor_denominator.w[0]=1;
        result.active_count=1;
        result.cdf_end=result.mass=uint64_t(1)<<63;
        if(active_sets)active_sets[sorted[0]]=1;
        return true;
    }

    g=sub(shifted(1,149),shifted(count,118));
    U192 prefix{};
    uint32_t h=0;
    for(uint32_t i=0;i<count;++i) {
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CdfStep,1);
        const U192 d=distance_scaled(maximum,row[sorted[i]]);
        prefix=add(prefix,d);
        if(compare(multiply(d,i+1),add(prefix,g))<0) {
            h=i+1;
            active_sum=prefix;
        }
    }
    result.active_count=h;
    result.q=shifted(h,149);
    if(active_sets)for(uint32_t i=0;i<h;++i)active_sets[sorted[i]]=1;
    return true;
}

// The caller restores original category order between projection and CDF,
// preserving the sampler's numerical and native-work event order.
__device__ bool retain_selected_probability(
        const float* row,const uint32_t* legal,uint32_t count,
        bool fixed_choice,uint32_t demonstrated_choice,Receipt& result,
        float maximum,U192 g,U192 active_sum,semantic_graph::NativeWorkTally* work) {
    if(!count)return false;
    if(count==1)return !fixed_choice || demonstrated_choice==result.choice;
    const uint32_t h=result.active_count;
    U192 cumulative{};
    uint64_t lower=0;
    for(uint32_t index=0;index<count;++index) {
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CdfStep,1);
        const uint32_t category=legal[index];
        const U192 base=add(active_sum,g);
        const U192 hd=multiply(distance_scaled(maximum,row[category]),h);
        U192 p=shifted(h,118);
        if(compare(base,hd)>0)p=add(p,sub(base,hd));
        const U192 below=cumulative;
        cumulative=add(cumulative,p);
        const uint64_t upper=boundary(cumulative,h);
        const bool selected=fixed_choice ? category==demonstrated_choice
            : result.draw>=lower && result.draw<upper;
        if(selected) {
            result.choice=category;
            result.p=p;
            result.cdf_start=lower;
            result.cdf_end=upper;
            result.selected_rank=index;
            result.cumulative_mass_below=below;
            result.mass=upper-lower;
            result.factor_denominator=multiply(shifted(h,86),result.mass);
        }
        lower=upper;
    }
    return compare(cumulative,result.q)==0 && lower==(uint64_t(1)<<63) && result.mass!=0;
}

// Monotonic order-reversing key for finite IEEE-754 floats (descending by value,
// normalizing -0.0f to +0.0f so ties preserve original ascending category index
// under a stable LSD radix sort).
__device__ inline uint32_t float_to_desc_u32(float value) {
    uint32_t bits=__float_as_uint(value);
    if(bits==0x80000000U)bits=0U;
    return (bits&0x80000000U) ? bits : (bits^0x7fffffffU);
}

// Exact conditional cell projection when categories with row[i] == maximum
// (d == 0, count eq_count) and categories with 0 < d < g (strict_near[0..strict_near_count),
// sorted by descending row then ascending index) are already separated.
// Because g < 2^149 and d_0 == 0, any category with d >= g has
// sum_{k < i} (d_i - d_k) >= d_i - d_0 = d_i >= g, so it can never enter the active set.
__device__ inline bool prepare_conditional_cell_separated(
        const float* row,uint32_t count,float maximum,uint32_t eq_count,
        const uint32_t* strict_near,uint32_t strict_near_count,uint8_t* active_sets,
        Receipt& result,U192& g,U192& active_sum,
        semantic_graph::NativeWorkTally* work) {
    if(!count || !eq_count)return false;
    result.legal_count=count;
    g=sub(shifted(1,149),shifted(count,118));
    U192 prefix{};
    uint32_t h=eq_count;
    active_sum=U192{};
    semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CdfStep,
        uint64_t(eq_count)+uint64_t(strict_near_count));
    for(uint32_t k=0;k<strict_near_count;++k) {
        const uint32_t i=eq_count+k;
        const U192 d=distance_scaled(maximum,row[strict_near[k]]);
        prefix=add(prefix,d);
        if(compare(multiply(d,i+1),add(prefix,g))<0) {
            h=i+1;
            active_sum=prefix;
        }
    }
    result.active_count=h;
    result.q=shifted(h,149);
    if(active_sets) {
        const uint32_t extra_h=h-eq_count;
        for(uint32_t k=0;k<extra_h;++k)active_sets[strict_near[k]]=1;
    }
    return true;
}

// Exact finalization of retain_selected_probability from precomputed per-chunk U192 sums
// (partitioned into nchunks contiguous slices c_begin(t) = t * count / nchunks).
// Mutates chunk_sums in-place into inclusive prefix sums to avoid a 6 KiB stack array.
// Bit-identical to retain_selected_probability on all inputs.
__device__ inline bool retain_selected_probability_from_chunks(
        const float* row,const uint32_t* legal,bool full_legal,uint32_t count,
        uint32_t nchunks,U192* chunk_sums,const uint8_t* chunk_has_extra,
        bool fixed_choice,uint32_t demonstrated_choice,Receipt& result,
        float maximum,U192 g,U192 active_sum,semantic_graph::NativeWorkTally* work) {
    if(!count || !nchunks || nchunks>256)return false;
    const uint32_t h=result.active_count;
    const U192 floor=shifted(h,118);
    const U192 base=add(active_sum,g);
    for(uint32_t t=1;t<nchunks;++t) {
        chunk_sums[t]=add(chunk_sums[t-1],chunk_sums[t]);
    }
    const U192 total_cum=chunk_sums[nchunks-1];
    const uint64_t total_upper=boundary(total_cum,h);
    if(compare(total_cum,result.q)!=0 || total_upper!=(uint64_t(1)<<63)) {
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CdfStep,nchunks);
        return false;
    }
    uint32_t target_t=nchunks;
    if(fixed_choice) {
        if(full_legal) {
            if(demonstrated_choice<count) {
                for(uint32_t t=0;t<nchunks;++t) {
                    const uint32_t cb=uint32_t((uint64_t(t)*count)/nchunks);
                    const uint32_t ce=uint32_t((uint64_t(t+1)*count)/nchunks);
                    if(demonstrated_choice>=cb && demonstrated_choice<ce) { target_t=t;break; }
                }
            }
        } else {
            for(uint32_t t=0;t<nchunks;++t) {
                const uint32_t cb=uint32_t((uint64_t(t)*count)/nchunks);
                const uint32_t ce=uint32_t((uint64_t(t+1)*count)/nchunks);
                if(cb<ce && legal[cb]<=demonstrated_choice && demonstrated_choice<=legal[ce-1]) {
                    target_t=t;break;
                }
            }
        }
    } else {
        uint32_t lo=0,hi=nchunks;
        while(lo<hi) {
            const uint32_t mid=lo+((hi-lo)>>1);
            if(boundary(chunk_sums[mid],h)>result.draw)hi=mid;
            else lo=mid+1;
        }
        target_t=lo;
    }
    if(target_t>=nchunks) {
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CdfStep,nchunks);
        return false;
    }
    const uint32_t cb=uint32_t((uint64_t(target_t)*count)/nchunks);
    const uint32_t ce=uint32_t((uint64_t(target_t+1)*count)/nchunks);
    const U192 chunk_start=target_t ? chunk_sums[target_t-1] : U192{};
    bool found=false;
    if(!chunk_has_extra[target_t]) {
        uint32_t sel_idx=ce;
        if(fixed_choice) {
            if(full_legal) {
                sel_idx=demonstrated_choice;
            } else {
                uint32_t lo=cb,hi=ce;
                while(lo<hi) {
                    const uint32_t mid=lo+((hi-lo)>>1);
                    if(legal[mid]<demonstrated_choice)lo=mid+1;
                    else hi=mid;
                }
                if(lo<ce && legal[lo]==demonstrated_choice)sel_idx=lo;
            }
        } else {
            uint32_t lo=0,hi=ce-cb;
            while(lo<hi) {
                const uint32_t mid=lo+((hi-lo)>>1);
                const U192 cum_mid=add(chunk_start,multiply(floor,uint64_t(mid)+1ULL));
                if(boundary(cum_mid,h)>result.draw)hi=mid;
                else lo=mid+1;
            }
            if(lo<ce-cb)sel_idx=cb+lo;
        }
        if(sel_idx<ce) {
            const uint32_t category=full_legal ? sel_idx : legal[sel_idx];
            const U192 below=add(chunk_start,multiply(floor,uint64_t(sel_idx-cb)));
            const uint64_t lower=sel_idx==0 ? 0ULL : boundary(below,h);
            const uint64_t upper=boundary(add(below,floor),h);
            const bool selected=fixed_choice ? (category==demonstrated_choice)
                : (result.draw>=lower && result.draw<upper);
            if(selected) {
                result.choice=category;
                result.p=floor;
                result.cdf_start=lower;
                result.cdf_end=upper;
                result.selected_rank=sel_idx;
                result.cumulative_mass_below=below;
                result.mass=upper-lower;
                result.factor_denominator=multiply(shifted(h,86),result.mass);
                found=true;
            }
        }
        const uint64_t steps=uint64_t(nchunks)+16ULL;
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CdfStep,
            steps<uint64_t(count) ? steps : uint64_t(count));
    } else {
        U192 cumulative=chunk_start;
        uint64_t lower=cb==0 ? 0ULL : boundary(cumulative,h);
        for(uint32_t index=cb;index<ce;++index) {
            const uint32_t category=full_legal ? index : legal[index];
            const float z=row[category];
            U192 p=floor;
            if(double(maximum)-double(z)<2.0) {
                const U192 hd=multiply(distance_scaled(maximum,z),h);
                if(compare(base,hd)>0)p=add(p,sub(base,hd));
            }
            const U192 below=cumulative;
            cumulative=add(cumulative,p);
            const uint64_t upper=boundary(cumulative,h);
            const bool selected=fixed_choice ? (category==demonstrated_choice)
                : (result.draw>=lower && result.draw<upper);
            if(selected) {
                result.choice=category;
                result.p=p;
                result.cdf_start=lower;
                result.cdf_end=upper;
                result.selected_rank=index;
                result.cumulative_mass_below=below;
                result.mass=upper-lower;
                result.factor_denominator=multiply(shifted(h,86),result.mass);
                found=true;
            }
            lower=upper;
        }
        const uint64_t steps=uint64_t(nchunks)+uint64_t(ce-cb);
        semantic_graph::charge_native(work,semantic_graph::NativeWorkEvent::CdfStep,
            steps<uint64_t(count) ? steps : uint64_t(count));
    }
    return found && result.mass!=0;
}

} // namespace semantic_conditional_policy
