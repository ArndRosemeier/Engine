//! `#[derive(Keep)]`: writes a type field by field, in the order it names
//! them, and reads it back the same way. A field whose type cannot be kept
//! stops the build, so nothing is left out unseen.

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{parse_macro_input, Data, DeriveInput, Fields};

/// See `engine_shelf::Keep`. A field marked `#[keep(anew)]` is not written
/// and comes back as its type's default: what a program fills while it runs
/// (handles into a world, a cache).
#[proc_macro_derive(Keep, attributes(keep))]
pub fn keep(input: TokenStream) -> TokenStream {
    let mut input = parse_macro_input!(input as DeriveInput);
    // (What a type is made of must be kept too.)
    for of in input.generics.type_params_mut() {
        of.bounds.push(syn::parse_quote!(::engine_shelf::Keep));
    }
    let name = &input.ident;
    let (generics, types, wheres) = input.generics.split_for_impl();
    let (put, take) = match &input.data {
        Data::Struct(s) => {
            let (bind, puts, takes) = fields(&s.fields);
            (
                quote! { let Self #bind = self; #puts },
                quote! { Ok(Self #takes) },
            )
        }
        Data::Enum(e) => {
            let mut puts = vec![];
            let mut takes = vec![];
            for (n, v) in e.variants.iter().enumerate() {
                let (ident, n) = (&v.ident, n as u32);
                let (bind, put, take) = fields(&v.fields);
                puts.push(
                    quote! { Self::#ident #bind => { ::engine_shelf::Keep::put(&#n, __out); #put } },
                );
                takes.push(quote! { #n => Ok(Self::#ident #take), });
            }
            (
                quote! { match self { #(#puts)* } },
                quote! {
                    match <u32 as ::engine_shelf::Keep>::take(__from)? {
                        #(#takes)*
                        n => Err(::engine_shelf::Damaged::variant(stringify!(#name), n)),
                    }
                },
            )
        }
        Data::Union(_) => {
            return syn::Error::new_spanned(name, "a union cannot be kept")
                .to_compile_error()
                .into()
        }
    };
    quote! {
        impl #generics ::engine_shelf::Keep for #name #types #wheres {
            fn put(&self, __out: &mut ::engine_shelf::Out) { #put }
            fn take(__from: &mut ::engine_shelf::In<'_>) -> Result<Self, ::engine_shelf::Damaged> { #take }
        }
    }
    .into()
}

/// `#[keep(anew)]`. Anything else in there is a mistake.
fn anew(field: &syn::Field) -> bool {
    field.attrs.iter().any(|a| {
        a.path().is_ident("keep") && {
            let word = a.parse_args::<syn::Ident>();
            assert!(
                word.is_ok_and(|w| w == "anew"),
                "`keep` knows only `#[keep(anew)]`"
            );
            true
        }
    })
}

/// How to take the fields apart, put them away, and read them back.
fn fields(
    fields: &Fields,
) -> (
    proc_macro2::TokenStream,
    proc_macro2::TokenStream,
    proc_macro2::TokenStream,
) {
    let names: Vec<_> = (fields.iter().enumerate())
        .map(|(i, f)| f.ident.clone().unwrap_or_else(|| format_ident!("f{i}")))
        .collect();
    let binds = (fields.iter().zip(&names)).map(|(f, name)| match (anew(f), &f.ident) {
        (false, _) => quote! { #name },
        (true, Some(_)) => quote! { #name: _ },
        (true, None) => quote! { _ },
    });
    let puts = (fields.iter().zip(&names))
        .filter(|(f, _)| !anew(f))
        .map(|(_, name)| quote! { ::engine_shelf::Keep::put(#name, __out); });
    let puts = quote! { #(#puts)* };
    let takes = fields.iter().map(|f| {
        if anew(f) {
            quote! { ::core::default::Default::default() }
        } else {
            quote! { ::engine_shelf::Keep::take(__from)? }
        }
    });
    match fields {
        Fields::Named(_) => (
            quote! { { #(#binds),* } },
            puts,
            quote! { { #(#names: #takes),* } },
        ),
        Fields::Unnamed(_) => (quote! { ( #(#binds),* ) }, puts, quote! { ( #(#takes),* ) }),
        Fields::Unit => (quote!(), quote!(), quote!()),
    }
}
